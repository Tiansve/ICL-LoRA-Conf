"""Error Analysis: Automatic diagnostics, anonymized manual annotation tables, and McNemar tests."""

from __future__ import annotations

import argparse
import csv
import logging
import random
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from scipy import stats as sp_stats

from lrmt import config, scoring

log = logging.getLogger("error_analysis")

ANNOTATION_FIELDS = [
    "model", "src", "lang_name", "tgt", "n", "seed", "best_k", "sent_id",
    "source_text", "reference_text",
    "icl_translation", "lora_translation",
    "icl_chrf", "lora_chrf", "delta_chrf",
    "auto_icl_off_target", "auto_lora_off_target",
    "auto_icl_repetition", "auto_lora_repetition",
    "icl_omission", "icl_named_entity", "icl_wrong_language", "icl_hallucination", "icl_repetition",
    "lora_omission", "lora_named_entity", "lora_wrong_language", "lora_hallucination", "lora_repetition",
    "notes",
]

MANUAL_CODE_FIELDS = [
    "model", "src", "lang_name", "tgt", "n", "seed", "icl_k", "sent_id",
    "icl_chrf", "lora_chrf", "delta_chrf",
    "auto_icl_off_target", "auto_lora_off_target",
    "auto_icl_repetition", "auto_lora_repetition",
    "icl_omission", "icl_named_entity", "icl_wrong_language", "icl_hallucination", "icl_repetition",
    "lora_omission", "lora_named_entity", "lora_wrong_language", "lora_hallucination", "lora_repetition",
]

ERROR_TYPES = ("omission", "named_entity", "wrong_language", "hallucination", "repetition")


def summarize_auto_errors(scores_df: pd.DataFrame, *, out_dir: Path) -> pd.DataFrame:
    if scores_df.empty:
        return pd.DataFrame()

    has_echo = "echo_rate" in scores_df.columns
    rows: list[dict[str, Any]] = []
    for (model, tgt, strategy, src), grp in scores_df.groupby(["model", "tgt", "strategy", "src"], sort=True):
        if strategy == "zeroshot":
            r = grp.iloc[0]
            rows.append({
                "model": model, "tgt": tgt, "src": src, "strategy": "zeroshot", "n": 0,
                "chrf_mean": round(float(r["chrf"]), 4),
                "off_target_rate": round(float(r["off_target_rate"]), 4),
                "rep_rate": round(float(r["rep_rate"]), 4),
                "empty_rate": round(float(r["empty_rate"]), 4),
                "echo_rate": round(float(r["echo_rate"]), 4) if has_echo else 0.0,
            })
        elif strategy == "lora":
            for n_val, n_grp in grp.groupby("n"):
                rows.append({
                    "model": model, "tgt": tgt, "src": src, "strategy": "lora", "n": int(n_val),
                    "chrf_mean": round(float(n_grp["chrf"].mean()), 4),
                    "off_target_rate": round(float(n_grp["off_target_rate"].mean()), 4),
                    "rep_rate": round(float(n_grp["rep_rate"].mean()), 4),
                    "empty_rate": round(float(n_grp["empty_rate"].mean()), 4),
                    "echo_rate": round(float(n_grp["echo_rate"].mean()), 4) if has_echo else 0.0,
                })
        elif strategy == "icl":
            k20_grp = grp[grp["k"].astype(int) == 20]
            if not k20_grp.empty:
                for n_val, n_grp in k20_grp.groupby("n"):
                    rows.append({
                        "model": model, "tgt": tgt, "src": src, "strategy": "icl_k20", "n": int(n_val),
                        "chrf_mean": round(float(n_grp["chrf"].mean()), 4),
                        "off_target_rate": round(float(n_grp["off_target_rate"].mean()), 4),
                        "rep_rate": round(float(n_grp["rep_rate"].mean()), 4),
                        "empty_rate": round(float(n_grp["empty_rate"].mean()), 4),
                        "echo_rate": round(float(n_grp["echo_rate"].mean()), 4) if has_echo else 0.0,
                    })
            best_k_grp = (
                grp.sort_values(["chrf", "k"], ascending=[False, True])
                .groupby(["seed", "n"], as_index=False)
                .first()
            )
            for n_val, n_grp in best_k_grp.groupby("n"):
                rows.append({
                    "model": model, "tgt": tgt, "src": src, "strategy": "icl_best", "n": int(n_val),
                    "chrf_mean": round(float(n_grp["chrf"].mean()), 4),
                    "off_target_rate": round(float(n_grp["off_target_rate"].mean()), 4),
                    "rep_rate": round(float(n_grp["rep_rate"].mean()), 4),
                    "empty_rate": round(float(n_grp["empty_rate"].mean()), 4),
                    "echo_rate": round(float(n_grp["echo_rate"].mean()), 4) if has_echo else 0.0,
                })

    auto_df = pd.DataFrame(rows)
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    out_csv = tables_dir / "error_auto_summary.csv"
    auto_df.to_csv(out_csv, index=False)
    log.info("wrote %d automatic error summary rows to %s", len(auto_df), out_csv)
    return auto_df


def _mcnemar_pvalue(icl_col: pd.Series, lora_col: pd.Series) -> float:
    b = int(((icl_col == 0) & (lora_col == 1)).sum())
    c = int(((icl_col == 1) & (lora_col == 0)).sum())
    if b + c == 0:
        return 1.0
    return float(sp_stats.binomtest(b, b + c, 0.5).pvalue)


def export_manual_error_tables(out_dir: Path) -> pd.DataFrame:
    """Export text-free manual error codes and McNemar summary table."""
    tables_dir = out_dir / "tables"
    annotated_sheet = tables_dir / "error_annotation_sheet_annotated.csv"
    codes_csv = tables_dir / "error_manual_codes.csv"

    existing_comet: dict[tuple[str, int], tuple[str, str, str]] = {}
    if codes_csv.is_file():
        prev_df = pd.read_csv(codes_csv)
        if {"icl_comet", "lora_comet", "delta_comet"}.issubset(prev_df.columns):
            for _, r in prev_df.iterrows():
                if pd.notna(r["icl_comet"]):
                    existing_comet[(str(r["src"]), int(r["sent_id"]))] = (
                        str(r["icl_comet"]), str(r["lora_comet"]), str(r["delta_comet"])
                    )

    if annotated_sheet.is_file():
        raw_df = pd.read_csv(annotated_sheet)
        code_rows: list[dict[str, Any]] = []
        for _, r in raw_df.iterrows():
            icl_k = int(r["icl_k"]) if "icl_k" in raw_df.columns else int(r["best_k"])
            sid = int(r["sent_id"])
            src = str(r["src"])
            entry: dict[str, Any] = {
                "model": r["model"],
                "src": src,
                "lang_name": r["lang_name"],
                "tgt": r["tgt"],
                "n": int(r["n"]),
                "seed": int(r["seed"]),
                "icl_k": icl_k,
                "sent_id": sid,
                "icl_chrf": round(float(r["icl_chrf"]), 4),
                "lora_chrf": round(float(r["lora_chrf"]), 4),
                "delta_chrf": round(float(r["delta_chrf"]), 4),
                "auto_icl_off_target": int(r["auto_icl_off_target"]),
                "auto_lora_off_target": int(r["auto_lora_off_target"]),
                "auto_icl_repetition": int(r["auto_icl_repetition"]),
                "auto_lora_repetition": int(r["auto_lora_repetition"]),
            }
            for et in ERROR_TYPES:
                entry[f"icl_{et}"] = int(r[f"icl_{et}"])
                entry[f"lora_{et}"] = int(r[f"lora_{et}"])
            if (src, sid) in existing_comet:
                ic, lc, dc = existing_comet[(src, sid)]
                entry["icl_comet"] = float(ic)
                entry["lora_comet"] = float(lc)
                entry["delta_comet"] = float(dc)
            code_rows.append(entry)
        codes_df = pd.DataFrame(code_rows)
        codes_df.to_csv(codes_csv, index=False)
        log.info("exported %d text-free manual annotation rows to %s", len(codes_df), codes_csv)
    elif codes_csv.is_file():
        codes_df = pd.read_csv(codes_csv)
    else:
        return pd.DataFrame()

    if codes_df.empty:
        return pd.DataFrame()

    icl_err_cols = [f"icl_{et}" for et in ERROR_TYPES]
    lora_err_cols = [f"lora_{et}" for et in ERROR_TYPES]
    codes_df = codes_df.copy()
    codes_df["icl_total_errors"] = codes_df[icl_err_cols].sum(axis=1)
    codes_df["lora_total_errors"] = codes_df[lora_err_cols].sum(axis=1)

    summary_rows: list[dict[str, Any]] = []
    groups = [(src, grp) for src, grp in codes_df.groupby("src", sort=False)] + [("ALL", codes_df)]
    for label, grp in groups:
        lang_name = "All" if label == "ALL" else str(grp["lang_name"].iloc[0])
        row: dict[str, Any] = {
            "src": label,
            "lang_name": lang_name,
            "n_pairs": len(grp),
            "icl_mean_errors": round(float(grp["icl_total_errors"].mean()), 4),
            "lora_mean_errors": round(float(grp["lora_total_errors"].mean()), 4),
        }
        for et in ERROR_TYPES:
            ic_s = grp[f"icl_{et}"].astype(int)
            lo_s = grp[f"lora_{et}"].astype(int)
            row[f"icl_{et}_rate"] = round(float(ic_s.mean()), 4)
            row[f"lora_{et}_rate"] = round(float(lo_s.mean()), 4)
            row[f"{et}_mcnemar_p"] = round(_mcnemar_pvalue(ic_s, lo_s), 6)
        summary_rows.append(row)

    sum_df = pd.DataFrame(summary_rows)
    sum_csv = tables_dir / "error_manual_summary.csv"
    sum_df.to_csv(sum_csv, index=False)
    log.info("wrote manual error summary (McNemar tested) to %s", sum_csv)
    return sum_df


def sample_manual_annotation_sheet(
    scores_df: pd.DataFrame,
    *,
    outputs_dir: Path,
    out_dir: Path,
    model_key: str = "qwen3-8b",
    tgt_code: str = "cmn_Hans",
    langs: list[str] | None = None,
    n_pool: int = 200,
    seed: int = 1,
    n_samples: int = 50,
    overwrite: bool = False,
) -> Path | None:
    tables_dir = out_dir / "tables"
    sheet_path = tables_dir / "error_annotation_sheet.csv"
    if sheet_path.is_file() and not overwrite:
        return sheet_path

    target_langs = langs or config.pilot_codes()
    sub_icl = scores_df[
        (scores_df["model"] == model_key)
        & (scores_df["tgt"] == tgt_code)
        & (scores_df["strategy"] == "icl")
        & (scores_df["n"] == n_pool)
        & (scores_df["seed"] == seed)
    ]

    sampled_rows: list[dict[str, Any]] = []
    for src_code in target_langs:
        lang_icl = sub_icl[sub_icl["src"] == src_code]
        if lang_icl.empty:
            continue
        k20 = lang_icl[lang_icl["k"].astype(int) == 20]
        sel_row = k20.iloc[0] if not k20.empty else lang_icl.sort_values(["chrf", "k"], ascending=[False, True]).iloc[0]
        sel_k = int(sel_row["k"])

        icl_path = scoring.icl_output_path(
            model_key, src_code, tgt_code, k=sel_k, seed=seed, n=n_pool, out_dir=outputs_dir / "icl"
        )
        lora_path = scoring.lora_output_path(
            model_key, src_code, tgt_code, seed=seed, n=n_pool, out_dir=outputs_dir / "lora"
        )
        if not (icl_path.is_file() and lora_path.is_file()):
            continue

        icl_records = scoring.read_output_jsonl(icl_path)
        lora_records = scoring.read_output_jsonl(lora_path)
        if len(icl_records) != len(lora_records):
            continue

        total_sents = len(icl_records)
        rng = random.Random(f"error_sample:{src_code}:seed={seed}")
        chosen_ids = sorted(rng.sample(range(total_sents), k=min(n_samples, total_sents)))
        lang_name = config.language(src_code).name

        for sid in chosen_ids:
            rec_i = icl_records[sid]
            rec_l = lora_records[sid]
            hyp_i = str(rec_i["translation"])
            hyp_l = str(rec_l["translation"])
            ref_t = str(rec_i["reference"])
            chrf_i = scoring.sentence_chrf(hyp_i, ref_t)
            chrf_l = scoring.sentence_chrf(hyp_l, ref_t)

            sampled_rows.append({
                "model": model_key,
                "src": src_code,
                "lang_name": lang_name,
                "tgt": tgt_code,
                "n": n_pool,
                "seed": seed,
                "best_k": sel_k,
                "sent_id": sid,
                "source_text": rec_i["src"],
                "reference_text": ref_t,
                "icl_translation": hyp_i,
                "lora_translation": hyp_l,
                "icl_chrf": chrf_i,
                "lora_chrf": chrf_l,
                "delta_chrf": round(chrf_l - chrf_i, 4),
                "auto_icl_off_target": int(scoring.is_off_target(hyp_i, tgt_code)),
                "auto_lora_off_target": int(scoring.is_off_target(hyp_l, tgt_code)),
                "auto_icl_repetition": int(scoring.has_repetition(hyp_i)),
                "auto_lora_repetition": int(scoring.has_repetition(hyp_l)),
                "icl_omission": "", "icl_named_entity": "", "icl_wrong_language": "", "icl_hallucination": "", "icl_repetition": "",
                "lora_omission": "", "lora_named_entity": "", "lora_wrong_language": "", "lora_hallucination": "", "lora_repetition": "",
                "notes": "",
            })

    if not sampled_rows:
        return None

    tables_dir.mkdir(parents=True, exist_ok=True)
    with open(sheet_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ANNOTATION_FIELDS)
        writer.writeheader()
        writer.writerows(sampled_rows)
    log.info("wrote %d manual error annotation rows to %s", len(sampled_rows), sheet_path)
    return sheet_path


def run_error_analysis(
    *,
    scores_path: Path,
    outputs_dir: Path,
    out_dir: Path,
    model_key: str = "qwen3-8b",
    tgt_code: str = "cmn_Hans",
    langs: list[str] | None = None,
    n_pool: int = 200,
    seed: int = 1,
    n_samples: int = 50,
    resample: bool = False,
) -> pd.DataFrame:
    if not scores_path.is_file():
        raise FileNotFoundError(f"{scores_path} not found; run scripts/score.py first")

    scores_df = pd.read_csv(scores_path)
    auto_df = summarize_auto_errors(scores_df, out_dir=out_dir)
    sample_manual_annotation_sheet(
        scores_df,
        outputs_dir=outputs_dir,
        out_dir=out_dir,
        model_key=model_key,
        tgt_code=tgt_code,
        langs=langs,
        n_pool=n_pool,
        seed=seed,
        n_samples=n_samples,
        overwrite=resample,
    )
    export_manual_error_tables(out_dir)
    return auto_df


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, default=config.SCORE_DIR / "scores.csv")
    parser.add_argument("--outputs", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.ANALYSIS_DIR)
    parser.add_argument("--model", default="qwen3-8b")
    parser.add_argument("--tgt", default="cmn_Hans")
    parser.add_argument("--langs", nargs="*", default=None)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--n-samples", type=int, default=50)
    parser.add_argument("--resample", action="store_true")
    args = parser.parse_args()

    try:
        run_error_analysis(
            scores_path=args.scores,
            outputs_dir=args.outputs,
            out_dir=args.out_dir,
            model_key=args.model,
            tgt_code=args.tgt,
            langs=args.langs,
            n_pool=args.n,
            seed=args.seed,
            n_samples=args.n_samples,
            resample=args.resample,
        )
    except Exception as e:
        log.error("%s", e)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)
    sys.exit(main())
