"""RQ2 Analysis: Predicting Delta = chrF(LoRA) - chrF(ICL) from training-free indicators."""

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

from lrmt import config, stats

log = logging.getLogger("rq2")


def plot_rq2_diagnostics(
    lolo_df: pd.DataFrame,
    coef_df: pd.DataFrame,
    lolo_meta: dict[str, Any],
    *,
    tgt_code: str,
    out_dir: Path,
    stem_suffix: str = "",
    title_tag: str = "",
) -> list[Path]:
    """Plot Panel A (LOLO Predicted vs Observed Delta) and Panel B (Standardized Coefficients)."""
    if lolo_df.empty or coef_df.empty:
        return []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    obs = lolo_df["obs_delta"].to_numpy(dtype=np.float64)
    pred = lolo_df["pred_delta"].to_numpy(dtype=np.float64)
    lim = max(float(np.max(np.abs(np.concatenate([obs, pred])))) * 1.15, 2.0)

    ax1.axhline(0, color="#888888", linestyle="--", linewidth=1.0)
    ax1.axvline(0, color="#888888", linestyle="--", linewidth=1.0)
    ax1.plot([-lim, lim], [-lim, lim], color="#444444", linestyle=":", linewidth=1.2, label="Ideal (y = x)")

    markers = {50: "o", 200: "s", 997: "^"}
    colors = {50: "#1f77b8", 200: "#ff7f0e", 997: "#2ca02c"}
    for n_val, grp in lolo_df.groupby("n"):
        n_int = int(n_val)
        ax1.scatter(
            grp["obs_delta"], grp["pred_delta"],
            marker=markers.get(n_int, "o"), color=colors.get(n_int, "#1f77b4"),
            s=48, alpha=0.85, label=f"N = {n_int}",
        )

    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim, lim)
    ax1.set_xlabel("Observed $\\Delta$ = chrF(LoRA) - chrF(ICL)")
    ax1.set_ylabel("LOLO Predicted $\\hat{\\Delta}$")
    tag = title_tag or tgt_code
    sig_acc_val = lolo_meta.get("sig_only_sign_acc", np.nan)
    sig_str = f", SigAcc={sig_acc_val:.1%}" if pd.notna(sig_acc_val) else ""
    ax1.set_title(
        f"A. LOLO Cross-Validation ({tag})\n"
        f"Sign Acc={lolo_meta.get('sign_acc', 0):.1%}{sig_str}, "
        f"r={lolo_meta.get('pearson_r', 0):.2f}, PatMatch={lolo_meta.get('pattern_match_rate', 0):.1%}",
        fontsize=9.5,
    )
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax1.grid(True, linestyle="--", alpha=0.3)

    sub_coef = coef_df[coef_df["term"] != "const"].copy()
    y_pos = np.arange(len(sub_coef))
    coefs = sub_coef["ols_coef"].to_numpy(dtype=np.float64)
    ci_low = sub_coef["ci_low"].to_numpy(dtype=np.float64)
    ci_high = sub_coef["ci_high"].to_numpy(dtype=np.float64)
    err_left = coefs - ci_low
    err_right = ci_high - coefs

    ax2.axvline(0, color="#888888", linestyle="--", linewidth=1.0)
    ax2.errorbar(
        coefs, y_pos, xerr=[err_left, err_right],
        fmt="o", color="#d62728", markersize=6, linewidth=1.8, capsize=4, label="OLS (95% CI)",
    )
    ax2.scatter(sub_coef["ridge_coef"], y_pos, marker="x", color="#1f77b4", s=50, label="Ridge")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(sub_coef["term"].tolist(), fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("Standardized Coefficient")
    ax2.set_title(f"B. Standardized Predictors of $\\Delta$ ({tag})", fontsize=10)
    ax2.legend(loc="best", frameon=True, fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    suffix = f"_{stem_suffix}" if stem_suffix else ""
    for ext in ("pdf", "png"):
        p = out_dir / f"rq2_diagnostics_{tgt_code}{suffix}.{ext}"
        fig.savefig(p, dpi=220, bbox_inches="tight")
        saved.append(p)
    plt.close(fig)
    return saved


def _evaluate_ig_candidates(
    scopes: list[tuple[str, pd.DataFrame]],
    *,
    tgt_code: str,
    tables_dir: Path,
) -> None:
    rows: list[dict[str, Any]] = []
    specs = [
        ("parity_only", ["tok_parity", "info_parity"]),
        ("cond_ig_only", ["cond_ig_norm"]),
        ("parity_plus_cond_ig", ["tok_parity", "info_parity", "cond_ig_norm"]),
        ("parity_plus_zeroshot", ["tok_parity", "info_parity", "zeroshot"]),
    ]
    for scope_name, scope_raw in scopes:
        if "cond_ig_norm" not in scope_raw.columns or not scope_raw["cond_ig_norm"].notna().all():
            continue
        feat_df = stats.prepare_rq2_features(scope_raw, pivot="eng", extra_cols=("cond_ig_norm",))
        if len(feat_df) < 6:
            continue
        base_r: float | None = None
        for label, preds in specs:
            _, fit_meta = stats.fit_rq2_full_models(feat_df, predictors=preds)
            _, lolo_sum = stats.run_lolo_cv(feat_df, predictors=preds, estimator="ols")
            if not lolo_sum:
                continue
            if label == "parity_only":
                base_r = float(lolo_sum["pearson_r"])
            r50 = float(lolo_sum.get("within_r_N50", np.nan))
            r200 = float(lolo_sum.get("within_r_N200", np.nan))
            s_acc = float(lolo_sum["sign_acc"])
            logn_acc = float(lolo_sum["logn_only_sign_acc"])

            if "cond_ig_norm" in preds:
                if s_acc > logn_acc and r50 >= 0.50 and r200 >= 0.50:
                    decision = "strong_adopt"
                elif s_acc >= logn_acc or (base_r is not None and float(lolo_sum["pearson_r"]) - base_r >= 0.05):
                    decision = "moderate_discuss"
                else:
                    decision = "drop"
            else:
                decision = "reference"

            rows.append({
                "model_scope": scope_name,
                "tgt": tgt_code,
                "k_mode": "k20",
                "candidate": label,
                "decision": decision,
                "full_r2": fit_meta["r2"],
                **lolo_sum,
            })

    if rows:
        out_p = tables_dir / f"rq2_indicator_candidates_{tgt_code}.csv"
        pd.DataFrame(rows).to_csv(out_p, index=False)
        log.info("wrote %d candidate indicator evaluation rows to %s", len(rows), out_p)


def run_rq2(
    *,
    scores_path: Path,
    boot_path: Path | None,
    indicator_dir: Path,
    tgt_code: str,
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not scores_path.is_file():
        raise FileNotFoundError(f"{scores_path} not found; run scripts/score.py first")

    scores_df = pd.read_csv(scores_path)
    boot_df = pd.read_csv(boot_path) if (boot_path and boot_path.is_file()) else None
    ind_df = stats.load_indicators(indicator_dir, tgt_code=tgt_code, include_heldout=False)
    zs_split = str(ind_df["zeroshot_split"].iloc[0]) if not ind_df.empty else "devtest"

    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    spearman_df = stats.pivot_spearman_summary(ind_df)
    if not spearman_df.empty:
        spearman_df.to_csv(tables_dir / "rq2_pivot_spearman.csv", index=False)

    vif_cols = ["tok_parity", "info_parity", "zeroshot_chrf"]
    if "cond_ig_norm" in ind_df.columns and ind_df["cond_ig_norm"].notna().all():
        vif_cols.append("cond_ig_norm")
    vif_df = stats.compute_vif_table(ind_df, vif_cols)
    if not vif_df.empty:
        vif_df.to_csv(tables_dir / f"rq2_vif_{tgt_code}.csv", index=False)

    all_coefs: list[pd.DataFrame] = []
    lolo_summaries: list[dict[str, Any]] = []
    all_lolo_preds: list[pd.DataFrame] = []

    primary_lolo_df = pd.DataFrame()
    primary_coef_df = pd.DataFrame()
    primary_meta: dict[str, Any] = {}

    for k_mode in ("k20", "best"):
        obs_df = stats.aggregate_rq1_observations(scores_df, boot_df, tgt_code=tgt_code, k_mode=k_mode)
        if obs_df.empty:
            continue

        rq2_raw = stats.build_rq2_dataset(obs_df, ind_df)
        models_present = sorted(rq2_raw["model"].unique().tolist())
        scopes: list[tuple[str, pd.DataFrame]] = []
        if len(models_present) > 1:
            for mkey in models_present:
                scopes.append((mkey, rq2_raw[rq2_raw["model"] == mkey].reset_index(drop=True)))
            scopes.append(("pooled", rq2_raw))
        elif models_present:
            scopes.append((models_present[0], rq2_raw))

        if k_mode == "k20":
            _evaluate_ig_candidates(scopes, tgt_code=tgt_code, tables_dir=tables_dir)

        for scope_name, scope_raw in scopes:
            for pivot in ("eng", "zh"):
                feat_df = stats.prepare_rq2_features(scope_raw, pivot=pivot)
                if len(feat_df) < 6:
                    continue

                for include_zs in (True, False):
                    coef_df, fit_meta = stats.fit_rq2_full_models(feat_df, include_zeroshot=include_zs)
                    coef_df.insert(0, "k_mode", k_mode)
                    coef_df.insert(1, "zeroshot_split", zs_split)
                    coef_df.insert(2, "model_scope", scope_name)
                    coef_df.insert(3, "pivot", pivot)
                    coef_df.insert(4, "include_zeroshot", include_zs)
                    coef_df["r2"] = fit_meta["r2"]
                    coef_df["adj_r2"] = fit_meta["adj_r2"]
                    all_coefs.append(coef_df)

                    for estimator in ("ols", "ridge"):
                        pred_df, lolo_sum = stats.run_lolo_cv(
                            feat_df, include_zeroshot=include_zs, estimator=estimator
                        )
                        if not lolo_sum:
                            continue
                        lolo_row = {
                            "k_mode": k_mode,
                            "zeroshot_split": zs_split,
                            "model_scope": scope_name,
                            "tgt": tgt_code,
                            "pivot": pivot,
                            **lolo_sum,
                            "full_r2": fit_meta["r2"],
                            "full_adj_r2": fit_meta["adj_r2"],
                        }
                        lolo_summaries.append(lolo_row)
                        pred_df.insert(0, "k_mode", k_mode)
                        pred_df.insert(1, "zeroshot_split", zs_split)
                        pred_df.insert(2, "model_scope", scope_name)
                        pred_df.insert(3, "pivot", pivot)
                        pred_df.insert(4, "include_zeroshot", include_zs)
                        pred_df.insert(5, "estimator", estimator)
                        all_lolo_preds.append(pred_df)

                        if k_mode == "k20" and estimator == "ols" and pivot == "eng":
                            log.info(
                                "RQ2 LOLO [k20 scope=%-11s tgt=%s zs=%-5s(%s)]: sign=%.3f sig_sign=%s (logN=%.3f) r=%.3f",
                                scope_name, tgt_code, str(include_zs), zs_split,
                                lolo_sum["sign_acc"], str(lolo_sum["sig_only_sign_acc"]),
                                lolo_sum["logn_only_sign_acc"], lolo_sum["pearson_r"],
                            )

                        if k_mode == "k20" and include_zs and estimator == "ols":
                            if scope_name == "qwen3-8b" and pivot == "eng":
                                if len(scopes) == 1:
                                    primary_lolo_df, primary_coef_df, primary_meta = pred_df, coef_df, lolo_sum
                                else:
                                    plot_rq2_diagnostics(
                                        pred_df, coef_df, lolo_sum,
                                        tgt_code=tgt_code, out_dir=out_dir / "figures",
                                        stem_suffix="qwen3-8b", title_tag=f"{tgt_code}, Qwen3-8B, k=20",
                                    )
                            elif scope_name == "pooled" and pivot == "eng":
                                primary_lolo_df, primary_coef_df, primary_meta = pred_df, coef_df, lolo_sum
                            elif scope_name == "pooled" and pivot == "zh":
                                plot_rq2_diagnostics(
                                    pred_df, coef_df, lolo_sum,
                                    tgt_code=tgt_code, out_dir=out_dir / "figures",
                                    stem_suffix="pooled_zh", title_tag=f"{tgt_code}, Pooled zh-pivot, k=20",
                                )
                            elif primary_lolo_df.empty and pivot == "eng":
                                primary_lolo_df, primary_coef_df, primary_meta = pred_df, coef_df, lolo_sum

    if not all_coefs:
        return pd.DataFrame(), pd.DataFrame()

    coefs_out = pd.concat(all_coefs, ignore_index=True)
    lolo_sum_out = pd.DataFrame(lolo_summaries)
    lolo_preds_out = pd.concat(all_lolo_preds, ignore_index=True)

    coefs_out.to_csv(tables_dir / f"rq2_coefficients_{tgt_code}.csv", index=False)
    lolo_sum_out.to_csv(tables_dir / f"rq2_lolo_summary_{tgt_code}.csv", index=False)
    lolo_preds_out.to_csv(tables_dir / f"rq2_lolo_predictions_{tgt_code}.csv", index=False)

    if not primary_lolo_df.empty:
        fig_paths = plot_rq2_diagnostics(
            primary_lolo_df, primary_coef_df, primary_meta,
            tgt_code=tgt_code, out_dir=out_dir / "figures",
        )
        if fig_paths:
            log.info("saved RQ2 diagnostic plot: %s", fig_paths[0])

    return coefs_out, lolo_sum_out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, default=config.SCORE_DIR / "scores.csv")
    parser.add_argument("--bootstrap", type=Path, default=config.SCORE_DIR / "paired_bootstrap.csv")
    parser.add_argument("--indicators", type=Path, default=config.INDICATOR_DIR)
    parser.add_argument("--tgt", default="cmn_Hans", help="target language code (default: cmn_Hans)")
    parser.add_argument("--out-dir", type=Path, default=config.ANALYSIS_DIR)
    args = parser.parse_args()

    try:
        run_rq2(
            scores_path=args.scores,
            boot_path=args.bootstrap,
            indicator_dir=args.indicators,
            tgt_code=args.tgt,
            out_dir=args.out_dir,
        )
    except Exception as e:
        log.error("%s", e)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)
    sys.exit(main())
