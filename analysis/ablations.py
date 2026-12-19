"""Supplementary conference analyses: Zulu tuning, prompt format ablation, COMET, and external validation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from lrmt import config, stats

log = logging.getLogger("ablations")


def summarize_zulu_tuning(score_dir: Path, tables_dir: Path) -> pd.DataFrame:
    tuning_csv = score_dir / "lora_tuning.csv"
    if not tuning_csv.is_file():
        return pd.DataFrame()
    df = pd.read_csv(tuning_csv)
    if df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for (model, src, tgt, rank, lr), grp in df.groupby(["model", "src", "tgt", "rank", "learning_rate"], sort=True):
        row: dict[str, Any] = {
            "model": model,
            "src": src,
            "tgt": tgt,
            "rank": int(rank),
            "learning_rate": float(lr),
            "mean_chrf": round(float(grp["chrf"].mean()), 4),
            "mean_bleu": round(float(grp["bleu"].mean()), 4),
            "mean_chrfpp": round(float(grp["chrfpp"].mean()), 4),
        }
        for _, r in grp.iterrows():
            row[f"chrf_N{int(r['n'])}"] = round(float(r["chrf"]), 4)
        rows.append(row)

    out = pd.DataFrame(rows).sort_values(["model", "mean_chrf"], ascending=[True, False]).reset_index(drop=True)
    out_p = tables_dir / "ablation_zulu_tuning.csv"
    out.to_csv(out_p, index=False)
    log.info("wrote %d Zulu hyperparameter summary rows to %s", len(out), out_p)
    return out


def summarize_prompt_ablation(scores_df: pd.DataFrame, score_dir: Path, tables_dir: Path) -> pd.DataFrame:
    mt_csv = score_dir / "ablation_multiturn_scores.csv"
    if not mt_csv.is_file():
        return pd.DataFrame()
    mt_df = pd.read_csv(mt_csv)
    if mt_df.empty:
        return pd.DataFrame()

    mt_boot_csv = score_dir / "ablation_multiturn_bootstrap.csv"
    mt_boot = pd.read_csv(mt_boot_csv) if mt_boot_csv.is_file() else pd.DataFrame()
    lora_boot = mt_boot[mt_boot["comparison"] == "lora_vs_mt_icl"] if not mt_boot.empty else None

    lora_rows = scores_df[scores_df["strategy"] == "lora"]
    combined_mt = pd.concat([lora_rows, mt_df], ignore_index=True)

    rows: list[dict[str, Any]] = []
    for tgt_code in sorted(mt_df["tgt"].unique()):
        obs_mt = stats.aggregate_rq1_observations(combined_mt, lora_boot, tgt_code=tgt_code, k_mode="k20")
        obs_st = stats.aggregate_rq1_observations(scores_df, None, tgt_code=tgt_code, k_mode="k20")
        if obs_mt.empty or obs_st.empty:
            continue
        merged = obs_mt.merge(
            obs_st[["model", "src", "tgt", "n", "icl_chrf_mean", "delta_chrf"]],
            on=["model", "src", "tgt", "n"],
            suffixes=("_mt", "_st"),
        )
        for _, r in merged.iterrows():
            mt_sub = mt_df[
                (mt_df["model"] == r["model"]) & (mt_df["src"] == r["src"])
                & (mt_df["tgt"] == r["tgt"]) & (mt_df["n"].astype(int) == int(r["n"]))
                & (mt_df["k"].astype(int) == 20)
            ]
            st_sub = scores_df[
                (scores_df["strategy"] == "icl") & (scores_df["model"] == r["model"])
                & (scores_df["src"] == r["src"]) & (scores_df["tgt"] == r["tgt"])
                & (scores_df["n"].astype(float) == float(r["n"]))
                & (scores_df["k"].astype(float) == 20.0)
            ]
            rows.append({
                "model": r["model"],
                "src": r["src"],
                "tgt": r["tgt"],
                "n": int(r["n"]),
                "k_mode": "k20",
                "lora_chrf": r["lora_chrf_mean"],
                "st_icl_chrf": r["icl_chrf_mean_st"],
                "mt_icl_chrf": r["icl_chrf_mean_mt"],
                "mt_minus_st_chrf": round(float(r["icl_chrf_mean_mt"] - r["icl_chrf_mean_st"]), 4),
                "delta_lora_vs_st": r["delta_chrf_st"],
                "delta_lora_vs_mt": r["delta_chrf_mt"],
                "sig_dir_lora_vs_mt": int(r["sig_dir"]),
                "st_echo_rate": round(float(st_sub["echo_rate"].mean()), 4) if "echo_rate" in st_sub else np.nan,
                "mt_echo_rate": round(float(mt_sub["echo_rate"].mean()), 4) if "echo_rate" in mt_sub else np.nan,
            })

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out_p = tables_dir / "ablation_prompt_format.csv"
    out.to_csv(out_p, index=False)
    log.info("wrote %d prompt-format ablation rows to %s", len(out), out_p)
    return out


def summarize_comet(scores_df: pd.DataFrame, boot_df: pd.DataFrame | None, score_dir: Path, tables_dir: Path) -> None:
    comet_csv = score_dir / "comet_scores.csv"
    if comet_csv.is_file():
        c_df = pd.read_csv(comet_csv)
        c_boot_csv = score_dir / "comet_bootstrap.csv"
        c_boot = pd.read_csv(c_boot_csv) if c_boot_csv.is_file() else None
        source_codes = {lang.code for lang in config.source_languages(include_heldout=False)}

        summary_rows: list[dict[str, Any]] = []
        for tgt_code in sorted(c_df["tgt"].unique()):
            for k_mode in ("k20", "best"):
                c_obs = stats.aggregate_rq1_observations(
                    c_df, c_boot, tgt_code=tgt_code, k_mode=k_mode, metric_col="comet"
                )
                ch_obs = stats.aggregate_rq1_observations(
                    scores_df, boot_df, tgt_code=tgt_code, k_mode=k_mode, metric_col="chrf"
                )
                c_obs = c_obs[c_obs["src"].isin(source_codes)]
                ch_obs = ch_obs[ch_obs["src"].isin(source_codes)]
                if c_obs.empty:
                    continue
                joined = c_obs.merge(
                    ch_obs[["model", "src", "tgt", "n", "delta_chrf", "sig_dir"]],
                    on=["model", "src", "tgt", "n"],
                    suffixes=("_comet", "_chrf"),
                )
                for (model, n_val), grp in joined.groupby(["model", "n"], sort=True):
                    sign_agree = float(
                        (np.sign(grp["delta_comet"]) == np.sign(grp["delta_chrf"])).mean()
                    )
                    summary_rows.append({
                        "model": model,
                        "tgt": tgt_code,
                        "k_mode": k_mode,
                        "n": int(n_val),
                        "n_langs": len(grp),
                        "icl_comet_macro": round(float(grp["icl_comet_mean"].mean()), 4),
                        "lora_comet_macro": round(float(grp["lora_comet_mean"].mean()), 4),
                        "delta_comet_macro": round(float(grp["delta_comet"].mean()), 4),
                        "lora_wins": int((grp["sig_dir_comet"] > 0).sum()),
                        "ties": int((grp["sig_dir_comet"] == 0).sum()),
                        "icl_wins": int((grp["sig_dir_comet"] < 0).sum()),
                        "chrf_sign_agreement": round(sign_agree, 4),
                    })
        if summary_rows:
            out_p = tables_dir / "comet_rq1_summary.csv"
            pd.DataFrame(summary_rows).to_csv(out_p, index=False)
            log.info("wrote %d COMET RQ1 summary rows to %s", len(summary_rows), out_p)

    manual_csv = tables_dir / "error_manual_codes.csv"
    if manual_csv.is_file():
        m_df = pd.read_csv(manual_csv)
        if {"icl_comet", "lora_comet", "delta_comet"}.issubset(m_df.columns) and m_df["icl_comet"].notna().any():
            err_types = ("omission", "named_entity", "wrong_language", "hallucination", "repetition")
            m_df["icl_errs"] = m_df[[f"icl_{e}" for e in err_types]].sum(axis=1)
            m_df["lora_errs"] = m_df[[f"lora_{e}" for e in err_types]].sum(axis=1)
            m_df["delta_errs"] = m_df["lora_errs"] - m_df["icl_errs"]
            m_df["delta_halluc"] = m_df["lora_hallucination"] - m_df["icl_hallucination"]

            corr_rows: list[dict[str, Any]] = []
            for label, sub in [("ALL", m_df), ("NON_SATURATED", m_df[m_df["src"] != "sat_Olck"])] + [
                (str(s), g) for s, g in m_df.groupby("src", sort=False)
            ]:
                sub_valid = sub.dropna(subset=["delta_comet", "delta_chrf"])
                if len(sub_valid) < 5:
                    continue
                r_err_comet = float(sp_stats.spearmanr(sub_valid["delta_comet"], -sub_valid["delta_errs"]).statistic)
                r_err_chrf = float(sp_stats.spearmanr(sub_valid["delta_chrf"], -sub_valid["delta_errs"]).statistic)
                corr_rows.append({
                    "subset": label,
                    "n_pairs": len(sub_valid),
                    "icl_comet_mean": round(float(sub_valid["icl_comet"].mean()), 4),
                    "lora_comet_mean": round(float(sub_valid["lora_comet"].mean()), 4),
                    "delta_comet_mean": round(float(sub_valid["delta_comet"].mean()), 4),
                    "spearman_comet_vs_fewer_errors": round(r_err_comet, 4) if not np.isnan(r_err_comet) else np.nan,
                    "spearman_chrf_vs_fewer_errors": round(r_err_chrf, 4) if not np.isnan(r_err_chrf) else np.nan,
                })
            if corr_rows:
                out_c = tables_dir / "comet_manual_correlation.csv"
                pd.DataFrame(corr_rows).to_csv(out_c, index=False)
                log.info("wrote COMET vs manual error correlations to %s", out_c)


def summarize_external_validation(
    scores_df: pd.DataFrame,
    boot_df: pd.DataFrame | None,
    indicator_dir: Path,
    tables_dir: Path,
) -> pd.DataFrame:
    ext_codes = {lang.code for lang in config.external_languages()}
    if not ext_codes or not scores_df["src"].isin(ext_codes).any():
        return pd.DataFrame()

    pred_tables: list[pd.DataFrame] = []
    sum_rows: list[dict[str, Any]] = []

    for tgt_code in sorted(scores_df[scores_df["src"].isin(ext_codes)]["tgt"].unique()):
        ind_df = stats.load_indicators(indicator_dir, tgt_code=tgt_code, include_external=True)
        for k_mode in ("k20", "best"):
            obs_df = stats.aggregate_rq1_observations(scores_df, boot_df, tgt_code=tgt_code, k_mode=k_mode)
            train_raw = stats.build_rq2_dataset(obs_df, ind_df, roles=("source",))
            ext_raw = stats.build_rq2_dataset(obs_df, ind_df, roles=("external",))
            if train_raw.empty or ext_raw.empty:
                continue

            for model_key in sorted(ext_raw["model"].unique()):
                tr_m = stats.prepare_rq2_features(train_raw[train_raw["model"] == model_key], pivot="eng")
                ex_m = stats.prepare_rq2_features(ext_raw[ext_raw["model"] == model_key], pivot="eng")
                if len(tr_m) < 6 or ex_m.empty:
                    continue
                for subset_tag, preds in [
                    ("tp_plus_ip_plus_zeroshot", ["tok_parity", "info_parity", "zeroshot"]),
                    ("ip_plus_zeroshot", ["info_parity", "zeroshot"]),
                    ("tp_plus_ip", ["tok_parity", "info_parity"]),
                ]:
                    for estimator in ("ols", "ridge"):
                        pred_df, s = stats.predict_cross_target(
                            tr_m, ex_m, predictors=preds, estimator=estimator, interaction_mode="info_only"
                        )
                        pred_df.insert(0, "k_mode", k_mode)
                        pred_df.insert(1, "subset", subset_tag)
                        pred_df.insert(2, "estimator", estimator)
                        pred_tables.append(pred_df)
                        sum_rows.append({
                            "model": model_key,
                            "tgt": tgt_code,
                            "k_mode": k_mode,
                            "subset": subset_tag,
                            **s,
                        })

    if sum_rows:
        pd.concat(pred_tables, ignore_index=True).to_csv(
            tables_dir / "external_validation_predictions.csv", index=False
        )
        sum_df = pd.DataFrame(sum_rows)
        out_p = tables_dir / "external_validation_summary.csv"
        sum_df.to_csv(out_p, index=False)
        log.info("wrote %d external validation summary rows to %s", len(sum_df), out_p)
        return sum_df
    return pd.DataFrame()


def run_ablations(
    *,
    scores_path: Path,
    boot_path: Path | None,
    indicator_dir: Path,
    out_dir: Path,
) -> None:
    if not scores_path.is_file():
        return
    scores_df = pd.read_csv(scores_path)
    boot_df = pd.read_csv(boot_path) if (boot_path and boot_path.is_file()) else None
    score_dir = scores_path.parent
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    summarize_zulu_tuning(score_dir, tables_dir)
    summarize_prompt_ablation(scores_df, score_dir, tables_dir)
    summarize_comet(scores_df, boot_df, score_dir, tables_dir)
    summarize_external_validation(scores_df, boot_df, indicator_dir, tables_dir)
