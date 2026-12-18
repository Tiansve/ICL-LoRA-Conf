"""Score translation output jsonl files and write summary CSV tables.

Scans outputs/icl/*.jsonl and outputs/lora/*.jsonl into scores/scores.csv,
paired_bootstrap.csv, and indicators/zeroshot.csv. Also scores optional
dev-split zero-shot runs (outputs/icl_dev/) and multi-turn ablation runs
(outputs/ablation_multiturn/icl/) when present.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

from lrmt import config, scoring

log = logging.getLogger("score")

SCORE_FIELDS = [
    "strategy", "model", "src", "tgt", "seed", "n", "k", "n_sents",
    "chrf", "bleu", "chrfpp", "off_target_rate", "rep_rate", "empty_rate", "echo_rate",
    "mean_prompt_tokens", "max_prompt_tokens", "file",
]

ZEROSHOT_FIELDS = [
    "model", "src", "name", "role", "tgt", "n_sents",
    "chrf", "bleu", "chrfpp", "off_target_rate", "rep_rate", "echo_rate",
    "mean_prompt_tokens", "max_prompt_tokens",
]

BOOTSTRAP_FIELDS = [
    "model", "src", "tgt", "seed", "n", "k_mode", "icl_k", "n_sents",
    "lora_chrf", "icl_chrf", "delta_chrf", "ci_low", "ci_high",
    "p_value", "significant", "direction",
]

ABLATION_BOOT_FIELDS = [
    "comparison", "model", "src", "tgt", "seed", "n", "k_mode", "icl_k", "n_sents",
    "lhs_chrf", "rhs_chrf", "delta_chrf", "ci_low", "ci_high",
    "p_value", "significant", "direction",
]


def discover_files() -> list[Path]:
    files: list[Path] = []
    for subdir in ("icl", "lora"):
        folder = config.OUTPUT_DIR / subdir
        if folder.is_dir():
            files.extend(sorted(folder.glob("*.jsonl")))
    return files


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def to_zeroshot_row(row: dict) -> dict:
    lang = config.language(str(row["src"]))
    return {
        "model": row["model"],
        "src": row["src"],
        "name": lang.name,
        "role": lang.role,
        "tgt": row["tgt"],
        "n_sents": row["n_sents"],
        "chrf": row["chrf"],
        "bleu": row["bleu"],
        "chrfpp": row["chrfpp"],
        "off_target_rate": row["off_target_rate"],
        "rep_rate": row["rep_rate"],
        "echo_rate": row["echo_rate"],
        "mean_prompt_tokens": row["mean_prompt_tokens"],
        "max_prompt_tokens": row["max_prompt_tokens"],
    }


def compute_bootstrap_rows(
    score_rows: list[dict],
    path_by_name: dict[str, Path],
    *,
    n_boot: int,
) -> list[dict]:
    lora_by_key = {
        (r["model"], r["src"], r["tgt"], int(r["seed"]), int(r["n"])): r
        for r in score_rows
        if r["strategy"] == "lora"
    }
    icl_by_key: dict[tuple, list[dict]] = {}
    for r in score_rows:
        if r["strategy"] == "icl":
            key = (r["model"], r["src"], r["tgt"], int(r["seed"]), int(r["n"]))
            icl_by_key.setdefault(key, []).append(r)

    boot_rows: list[dict] = []
    if not (lora_by_key and icl_by_key):
        return boot_rows

    for key, lora_row in sorted(lora_by_key.items()):
        icl_candidates = icl_by_key.get(key)
        if not icl_candidates:
            continue
        model, src, tgt, seed, n = key
        lora_data = scoring.read_output_jsonl(path_by_name[str(lora_row["file"])])
        lora_hyps = [r["translation"] for r in lora_data]
        refs = [r["reference"] for r in lora_data]

        modes: list[tuple[str, dict]] = []
        k20_matches = [r for r in icl_candidates if int(r["k"]) == 20]
        if k20_matches:
            modes.append(("k20", k20_matches[0]))
        best_icl = max(icl_candidates, key=lambda r: (float(r["chrf"]), -int(r["k"])))
        modes.append(("best", best_icl))

        for k_mode, icl_row in modes:
            icl_data = scoring.read_output_jsonl(path_by_name[str(icl_row["file"])])
            if len(icl_data) != len(lora_data):
                continue
            icl_hyps = [r["translation"] for r in icl_data]
            res = scoring.paired_bootstrap_chrf(
                lora_hyps, icl_hyps, refs, n_boot=n_boot, seed=seed
            )
            boot_rows.append({
                "model": model, "src": src, "tgt": tgt, "seed": seed, "n": n,
                "k_mode": k_mode, "icl_k": int(icl_row["k"]),
                **res,
            })
    return boot_rows


def score_dev_zeroshot(dev_dir: Path, out_csv: Path) -> None:
    files = sorted(dev_dir.glob("*_k0.jsonl")) if dev_dir.is_dir() else []
    if not files:
        return
    zs_rows = [to_zeroshot_row(scoring.score_file(p)) for p in files]
    write_csv(out_csv, ZEROSHOT_FIELDS, zs_rows)
    log.info("wrote %d dev zero-shot rows to %s", len(zs_rows), out_csv)


def score_multiturn_ablation(
    ablation_dir: Path,
    main_rows: list[dict],
    main_paths: dict[str, Path],
    *,
    n_boot: int,
) -> None:
    files = sorted(ablation_dir.glob("*.jsonl")) if ablation_dir.is_dir() else []
    if not files:
        return
    mt_rows = [scoring.score_file(p) for p in files]
    mt_paths = {p.name: p for p in files}
    write_csv(config.SCORE_DIR / "ablation_multiturn_scores.csv", SCORE_FIELDS, mt_rows)
    log.info("wrote %d multi-turn ablation rows", len(mt_rows))

    lora_by_key = {
        (r["model"], r["src"], r["tgt"], int(r["seed"]), int(r["n"])): r
        for r in main_rows if r["strategy"] == "lora"
    }
    st_icl_by_key: dict[tuple, list[dict]] = {}
    for r in main_rows:
        if r["strategy"] == "icl":
            st_icl_by_key.setdefault(
                (r["model"], r["src"], r["tgt"], int(r["seed"]), int(r["n"])), []
            ).append(r)

    mt_icl_by_key: dict[tuple, list[dict]] = {}
    for r in mt_rows:
        if r["strategy"] == "icl":
            mt_icl_by_key.setdefault(
                (r["model"], r["src"], r["tgt"], int(r["seed"]), int(r["n"])), []
            ).append(r)

    ab_boot: list[dict] = []
    for key, mt_cands in sorted(mt_icl_by_key.items()):
        model, src, tgt, seed, n = key
        modes: list[tuple[str, dict]] = []
        k20 = [r for r in mt_cands if int(r["k"]) == 20]
        if k20:
            modes.append(("k20", k20[0]))
        modes.append(("best", max(mt_cands, key=lambda r: (float(r["chrf"]), -int(r["k"])))))

        for k_mode, mt_row in modes:
            mt_data = scoring.read_output_jsonl(mt_paths[str(mt_row["file"])])
            mt_hyps = [r["translation"] for r in mt_data]
            refs = [r["reference"] for r in mt_data]

            if key in lora_by_key:
                lora_data = scoring.read_output_jsonl(main_paths[str(lora_by_key[key]["file"])])
                if len(lora_data) == len(mt_data):
                    res = scoring.paired_bootstrap_chrf(
                        [r["translation"] for r in lora_data], mt_hyps, refs, n_boot=n_boot, seed=seed
                    )
                    ab_boot.append({
                        "comparison": "lora_vs_mt_icl",
                        "model": model, "src": src, "tgt": tgt, "seed": seed, "n": n,
                        "k_mode": k_mode, "icl_k": int(mt_row["k"]),
                        "n_sents": res["n_sents"],
                        "lhs_chrf": res["lora_chrf"], "rhs_chrf": res["icl_chrf"],
                        "delta_chrf": res["delta_chrf"],
                        "ci_low": res["ci_low"], "ci_high": res["ci_high"],
                        "p_value": res["p_value"], "significant": res["significant"],
                        "direction": res["direction"],
                    })

            st_cands = st_icl_by_key.get(key, [])
            st_match = (
                [r for r in st_cands if int(r["k"]) == 20]
                if k_mode == "k20"
                else ([max(st_cands, key=lambda r: (float(r["chrf"]), -int(r["k"])))] if st_cands else [])
            )
            if st_match:
                st_data = scoring.read_output_jsonl(main_paths[str(st_match[0]["file"])])
                if len(st_data) == len(mt_data):
                    res = scoring.paired_bootstrap_chrf(
                        mt_hyps, [r["translation"] for r in st_data], refs, n_boot=n_boot, seed=seed
                    )
                    ab_boot.append({
                        "comparison": "mt_icl_vs_st_icl",
                        "model": model, "src": src, "tgt": tgt, "seed": seed, "n": n,
                        "k_mode": k_mode, "icl_k": int(mt_row["k"]),
                        "n_sents": res["n_sents"],
                        "lhs_chrf": res["lora_chrf"], "rhs_chrf": res["icl_chrf"],
                        "delta_chrf": res["delta_chrf"],
                        "ci_low": res["ci_low"], "ci_high": res["ci_high"],
                        "p_value": res["p_value"], "significant": res["significant"],
                        "direction": res["direction"],
                    })

    if ab_boot:
        write_csv(config.SCORE_DIR / "ablation_multiturn_bootstrap.csv", ABLATION_BOOT_FIELDS, ab_boot)
        log.info("wrote %d multi-turn ablation bootstrap rows", len(ab_boot))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", nargs="*", type=Path, help="specific jsonl files (default: all in outputs/)")
    parser.add_argument("--out", type=Path, default=config.SCORE_DIR / "scores.csv")
    parser.add_argument("--zeroshot-out", type=Path, default=None)
    parser.add_argument("--zeroshot-dev-out", type=Path, default=None)
    parser.add_argument("--bootstrap-out", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    full_scan = args.files is None
    files = discover_files() if full_scan else args.files
    if not files:
        log.warning("no output jsonl files found to score")
        return 0

    score_rows: list[dict] = []
    zeroshot_rows: list[dict] = []
    path_by_name: dict[str, Path] = {p.name: p for p in files}
    for path in files:
        try:
            row = scoring.score_file(path)
        except Exception as e:
            log.error("failed to score %s: %s", path, e)
            return 1
        score_rows.append(row)
        log.info(
            "%-8s %-11s %s->%s seed=%-2s N=%-4s k=%-2s n=%-4d chrF=%6.2f BLEU=%6.2f echo=%.3f",
            row["strategy"], row["model"], row["src"], row["tgt"],
            row["seed"] or "-", row["n"] or "-", row["k"] if row["k"] != "" else "-",
            row["n_sents"], row["chrf"], row["bleu"], row["echo_rate"],
        )
        if row["strategy"] == "zeroshot":
            zeroshot_rows.append(to_zeroshot_row(row))

    write_csv(args.out, SCORE_FIELDS, score_rows)
    log.info("wrote %d rows to %s", len(score_rows), args.out)

    zs_out = args.zeroshot_out or (config.INDICATOR_DIR / "zeroshot.csv" if full_scan else None)
    if zeroshot_rows and zs_out is not None:
        write_csv(zs_out, ZEROSHOT_FIELDS, zeroshot_rows)
        log.info("wrote %d zero-shot rows to %s", len(zeroshot_rows), zs_out)

    boot_out = args.bootstrap_out or (config.SCORE_DIR / "paired_bootstrap.csv" if full_scan else None)
    if boot_out is not None:
        boot_rows = compute_bootstrap_rows(score_rows, path_by_name, n_boot=args.n_boot)
        if boot_rows:
            write_csv(boot_out, BOOTSTRAP_FIELDS, boot_rows)
            log.info("wrote %d paired bootstrap rows to %s", len(boot_rows), boot_out)

    if full_scan:
        zs_dev_out = args.zeroshot_dev_out or (config.INDICATOR_DIR / "zeroshot_dev.csv")
        score_dev_zeroshot(config.OUTPUT_DIR / "icl_dev", zs_dev_out)
        score_multiturn_ablation(
            config.OUTPUT_DIR / "ablation_multiturn" / "icl",
            score_rows,
            path_by_name,
            n_boot=args.n_boot,
        )

    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)
    sys.exit(main())
