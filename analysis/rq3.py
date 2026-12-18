"""RQ3 Analysis: Comparing Chinese main target (`cmn_Hans`) against English control (`eng_Latn`)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq1  # noqa: E402
import rq2  # noqa: E402
from lrmt import config, stats  # noqa: E402

log = logging.getLogger("rq3")


def plot_zh_vs_en_coefficients(
    comp_df: pd.DataFrame,
    *,
    out_dir: Path,
    model_key: str = "qwen3-8b",
    stem_suffix: str = "",
) -> list[Path]:
    sub = comp_df[comp_df["term"] != "const"].copy()
    if sub.empty:
        return []

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    y = np.arange(len(sub))
    height = 0.35

    ax.axvline(0, color="#888888", linestyle="--", linewidth=1.0)
    ax.barh(y - height / 2, sub["coef_cmn_Hans"], height=height, color="#d62728", alpha=0.85, label="Chinese (cmn_Hans)")
    ax.barh(y + height / 2, sub["coef_eng_Latn"], height=height, color="#1f77b4", alpha=0.85, label="English (eng_Latn)")

    ax.set_yticks(y)
    ax.set_yticklabels(sub["term"].tolist(), fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Standardized OLS Coefficient")
    ax.set_title(f"RQ3: Predictor Direction & Strength ({model_key}, Chinese vs. English, k=20)", fontsize=10.5)
    ax.legend(loc="best", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    suffix = f"_{stem_suffix}" if stem_suffix else ""
    for ext in ("pdf", "png"):
        p = out_dir / f"rq3_zh_vs_en_coefficients{suffix}.{ext}"
        fig.savefig(p, dpi=220, bbox_inches="tight")
        saved.append(p)
    plt.close(fig)
    return saved


def run_rq3(
    *,
    scores_path: Path,
    boot_path: Path | None,
    indicator_dir: Path,
    out_dir: Path,
    model_key: str | None = None,
) -> pd.DataFrame:
    if not scores_path.is_file():
        raise FileNotFoundError(f"{scores_path} not found; run scripts/score.py first")

    scores_df = pd.read_csv(scores_path)
    if "eng_Latn" not in set(scores_df["tgt"].unique()):
        log.warning("no eng_Latn rows in %s; skipping RQ3 comparison", scores_path)
        return pd.DataFrame()

    rq1.run_rq1(
        scores_path=scores_path,
        boot_path=boot_path,
        indicator_dir=indicator_dir,
        tgt_code="eng_Latn",
        out_dir=out_dir,
    )
    rq2.run_rq2(
        scores_path=scores_path,
        boot_path=boot_path,
        indicator_dir=indicator_dir,
        tgt_code="eng_Latn",
        out_dir=out_dir,
    )

    boot_df = pd.read_csv(boot_path) if (boot_path and boot_path.is_file()) else None
    ind_zh = stats.load_indicators(indicator_dir, tgt_code="cmn_Hans", include_heldout=False)
    ind_en = stats.load_indicators(indicator_dir, tgt_code="eng_Latn", include_heldout=False)

    zh_models = set(scores_df[(scores_df["tgt"] == "cmn_Hans") & (scores_df["strategy"] == "lora")]["model"].unique())
    en_models = set(scores_df[(scores_df["tgt"] == "eng_Latn") & (scores_df["strategy"] == "lora")]["model"].unique())
    models_to_run = [model_key] if model_key else sorted(zh_models & en_models)

    comp_rows: list[dict[str, Any]] = []
    transfer_rows: list[dict[str, Any]] = []

    for mkey in models_to_run:
        for k_mode in ("k20", "best"):
            obs_zh = stats.aggregate_rq1_observations(scores_df, boot_df, tgt_code="cmn_Hans", k_mode=k_mode)
            obs_en = stats.aggregate_rq1_observations(scores_df, boot_df, tgt_code="eng_Latn", k_mode=k_mode)
            obs_zh = obs_zh[obs_zh["model"] == mkey]
            obs_en = obs_en[obs_en["model"] == mkey]
            if obs_zh.empty or obs_en.empty:
                continue

            feat_zh = stats.prepare_rq2_features(stats.build_rq2_dataset(obs_zh, ind_zh), pivot="eng")
            feat_en = stats.prepare_rq2_features(stats.build_rq2_dataset(obs_en, ind_en), pivot="eng")
            if len(feat_zh) < 6 or len(feat_en) < 6:
                continue

            for include_zs in (True, False):
                coef_zh, meta_zh = stats.fit_rq2_full_models(feat_zh, include_zeroshot=include_zs, interaction_mode="info_only")
                coef_en, meta_en = stats.fit_rq2_full_models(feat_en, include_zeroshot=include_zs, interaction_mode="info_only")

                merged_coef = coef_zh.merge(coef_en, on="term", suffixes=("_cmn_Hans", "_eng_Latn"))
                for _, r in merged_coef.iterrows():
                    c_zh = float(r["ols_coef_cmn_Hans"])
                    c_en = float(r["ols_coef_eng_Latn"])
                    comp_rows.append({
                        "model": mkey,
                        "k_mode": k_mode,
                        "include_zeroshot": include_zs,
                        "term": r["term"],
                        "coef_cmn_Hans": c_zh,
                        "p_cmn_Hans": float(r["ols_p_cmn_Hans"]),
                        "coef_eng_Latn": c_en,
                        "p_eng_Latn": float(r["ols_p_eng_Latn"]),
                        "same_direction": bool((c_zh >= 0 and c_en >= 0) or (c_zh < 0 and c_en < 0)),
                        "r2_cmn_Hans": meta_zh["r2"],
                        "r2_eng_Latn": meta_en["r2"],
                    })

                _, trans_sum = stats.predict_cross_target(
                    feat_zh, feat_en, include_zeroshot=include_zs, interaction_mode="info_only"
                )
                transfer_rows.append({"model": mkey, "k_mode": k_mode, **trans_sum})
                if k_mode == "k20":
                    log.info(
                        "RQ3 cross-target transfer [%s k20 zh->en, zs=%s]: sign_acc=%.3f sig_acc=%s r=%.3f rmse=%.2f",
                        mkey, include_zs, trans_sum["sign_acc"], str(trans_sum["sig_only_sign_acc"]),
                        trans_sum["pearson_r"], trans_sum["rmse"],
                    )

    if not comp_rows:
        return pd.DataFrame()

    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    comp_df = pd.DataFrame(comp_rows)
    trans_df = pd.DataFrame(transfer_rows)
    comp_df.to_csv(tables_dir / "rq3_target_comparison.csv", index=False)
    trans_df.to_csv(tables_dir / "rq3_cross_target_transfer.csv", index=False)

    for mkey in comp_df["model"].unique():
        primary_comp = comp_df[
            (comp_df["model"] == mkey) & (comp_df["k_mode"] == "k20") & (comp_df["include_zeroshot"] == True)  # noqa: E712
        ]
        suffix = "" if mkey == "qwen3-8b" else str(mkey)
        fig_paths = plot_zh_vs_en_coefficients(
            primary_comp, out_dir=out_dir / "figures", model_key=str(mkey), stem_suffix=suffix
        )
        if fig_paths:
            log.info("saved RQ3 comparison plot: %s", fig_paths[0])

    return comp_df


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, default=config.SCORE_DIR / "scores.csv")
    parser.add_argument("--bootstrap", type=Path, default=config.SCORE_DIR / "paired_bootstrap.csv")
    parser.add_argument("--indicators", type=Path, default=config.INDICATOR_DIR)
    parser.add_argument("--model", default=None, help="specific model key (default: all models with both zh and en)")
    parser.add_argument("--out-dir", type=Path, default=config.ANALYSIS_DIR)
    args = parser.parse_args()

    try:
        run_rq3(
            scores_path=args.scores,
            boot_path=args.bootstrap,
            indicator_dir=args.indicators,
            out_dir=args.out_dir,
            model_key=args.model,
        )
    except Exception as e:
        log.error("%s", e)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)
    sys.exit(main())
