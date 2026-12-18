"""Neural MT evaluation with COMET and paired bootstrap significance testing.

Scores outputs/icl/*.jsonl and outputs/lora/*.jsonl once per file, caches
sentence-level vectors under outputs/comet_cache/ for resumable runs, writes
scores/comet_scores.csv and scores/comet_bootstrap.csv, and attaches sentence
COMET scores to analysis/tables/error_manual_codes.csv when available.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lrmt import config, scoring

log = logging.getLogger("score_comet")

COMET_SCORE_FIELDS = [
    "comet_model", "strategy", "model", "src", "tgt", "seed", "n", "k", "n_sents",
    "comet", "file",
]

COMET_BOOT_FIELDS = [
    "comet_model", "model", "src", "tgt", "seed", "n", "k_mode", "icl_k", "n_sents",
    "lora_comet", "icl_comet", "delta_comet", "ci_low", "ci_high",
    "p_value", "significant", "direction",
]


def select_files(scope: str, scores_csv: Path) -> list[Path]:
    all_files = []
    for sub in ("icl", "lora"):
        folder = config.OUTPUT_DIR / sub
        if folder.is_dir():
            all_files.extend(sorted(folder.glob("*.jsonl")))
    if scope == "all" or not scores_csv.is_file():
        return all_files

    best_icl_files: set[str] = set()
    by_key: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = {}
    with open(scores_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["strategy"] == "icl":
                by_key.setdefault(
                    (row["model"], row["src"], row["tgt"], row["seed"], row["n"]), []
                ).append(row)
    for cands in by_key.values():
        best = max(cands, key=lambda r: (float(r["chrf"]), -int(r["k"])))
        best_icl_files.add(best["file"])

    selected: list[Path] = []
    for p in all_files:
        meta = scoring.parse_run_path(p)
        if meta.strategy in ("zeroshot", "lora") or meta.k == 20 or p.name in best_icl_files:
            selected.append(p)
    return selected


def model_slug(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)


def load_comet_model(model_name: str) -> Any:
    from comet import download_model, load_from_checkpoint

    cache_dir = os.environ.get("HF_HOME") or str(config.ROOT / ".hf_cache")
    ckpt_path = download_model(model_name, saving_directory=cache_dir)
    return load_from_checkpoint(ckpt_path)


def update_manual_codes_with_comet(
    manual_csv: Path,
    cache_dir: Path,
    scores_csv: Path,
) -> None:
    if not (manual_csv.is_file() and scores_csv.is_file()):
        return
    with open(manual_csv, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    updated = False
    for row in rows:
        model = row["model"]
        src = row["src"]
        tgt = row["tgt"]
        n = int(row["n"])
        seed = int(row["seed"])
        icl_k = int(row.get("icl_k") or row.get("best_k") or 20)
        sid = int(row["sent_id"])

        icl_stem = f"{model}_{src}_{tgt}_seed{seed}_N{n}_k{icl_k}"
        lora_stem = f"{model}_{src}_{tgt}_seed{seed}_N{n}"
        icl_npy = cache_dir / f"{icl_stem}.npy"
        lora_npy = cache_dir / f"{lora_stem}.npy"
        if not (icl_npy.is_file() and lora_npy.is_file()):
            continue
        icl_arr = np.load(icl_npy)
        lora_arr = np.load(lora_npy)
        if sid < len(icl_arr) and sid < len(lora_arr):
            ic = round(float(icl_arr[sid]), 4)
            lc = round(float(lora_arr[sid]), 4)
            row["icl_comet"] = ic
            row["lora_comet"] = lc
            row["delta_comet"] = round(lc - ic, 4)
            updated = True

    if updated:
        fieldnames = list(rows[0].keys())
        for extra in ("icl_comet", "lora_comet", "delta_comet"):
            if extra not in fieldnames:
                fieldnames.append(extra)
        with open(manual_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        log.info("attached sentence-level COMET scores to %s", manual_csv)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comet-model", default="Unbabel/wmt22-comet-da")
    parser.add_argument("--scope", choices=["primary", "all"], default="primary")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--gpus", type=int, default=1 if torch.cuda.is_available() else 0)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--limit-files", type=int, default=None)
    parser.add_argument("--scores-csv", type=Path, default=config.SCORE_DIR / "scores.csv")
    parser.add_argument("--out", type=Path, default=config.SCORE_DIR / "comet_scores.csv")
    parser.add_argument("--bootstrap-out", type=Path, default=config.SCORE_DIR / "comet_bootstrap.csv")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    files = select_files(args.scope, args.scores_csv)
    if args.limit_files is not None:
        files = files[: args.limit_files]
    if not files:
        log.warning("no output jsonl files found for COMET scoring")
        return 0

    slug = model_slug(args.comet_model)
    cache_dir = config.OUTPUT_DIR / "comet_cache" / slug
    cache_dir.mkdir(parents=True, exist_ok=True)

    pending: list[Path] = []
    for p in files:
        npy_path = cache_dir / f"{p.stem}.npy"
        if args.force or not npy_path.is_file():
            pending.append(p)

    if pending:
        log.info("loading COMET model %s to score %d file(s)...", args.comet_model, len(pending))
        comet_model = load_comet_model(args.comet_model)
        for idx, p in enumerate(pending, 1):
            records = scoring.read_output_jsonl(p)
            samples = [
                {"src": r["src"], "mt": r["translation"], "ref": r["reference"]}
                for r in records
            ]
            pred = comet_model.predict(
                samples, batch_size=args.batch_size, gpus=args.gpus, progress_bar=False
            )
            seg_scores = np.asarray(pred.scores, dtype=np.float32)
            tmp_npy = cache_dir / f"{p.stem}.tmp.npy"
            np.save(tmp_npy, seg_scores)
            tmp_npy.replace(cache_dir / f"{p.stem}.npy")
            log.info("[%d/%d] %s: COMET=%.4f", idx, len(pending), p.name, float(seg_scores.mean()))

    existing_rows: dict[tuple[str, str], dict[str, Any]] = {}
    if args.out.is_file() and not args.force:
        with open(args.out, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                existing_rows[(row["comet_model"], row["file"])] = row

    vectors_by_file: dict[str, np.ndarray] = {}
    for p in files:
        npy_path = cache_dir / f"{p.stem}.npy"
        if not npy_path.is_file():
            continue
        vec = np.load(npy_path)
        vectors_by_file[p.name] = vec
        meta = scoring.parse_run_path(p)
        existing_rows[(args.comet_model, p.name)] = {
            "comet_model": args.comet_model,
            "strategy": meta.strategy,
            "model": meta.model,
            "src": meta.src,
            "tgt": meta.tgt,
            "seed": "" if meta.seed is None else meta.seed,
            "n": "" if meta.n is None else meta.n,
            "k": "" if meta.k is None else meta.k,
            "n_sents": int(len(vec)),
            "comet": round(float(vec.mean()), 4),
            "file": p.name,
        }

    score_rows = [
        existing_rows[k]
        for k in sorted(existing_rows)
        if existing_rows[k]["comet_model"] == args.comet_model
    ]
    all_out_rows = [existing_rows[k] for k in sorted(existing_rows)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COMET_SCORE_FIELDS)
        writer.writeheader()
        writer.writerows(all_out_rows)
    log.info("wrote %d COMET summary rows to %s", len(all_out_rows), args.out)

    # Best-k lookup from primary chrF scores table (or COMET table if chrF absent).
    best_k_lookup: dict[tuple[str, str, str, int, int], int] = {}
    if args.scores_csv.is_file():
        tmp_cands: dict[tuple[str, str, str, int, int], list[tuple[float, int]]] = {}
        with open(args.scores_csv, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["strategy"] == "icl":
                    key = (row["model"], row["src"], row["tgt"], int(row["seed"]), int(row["n"]))
                    tmp_cands.setdefault(key, []).append((float(row["chrf"]), int(row["k"])))
        for key, pairs in tmp_cands.items():
            best_k_lookup[key] = max(pairs, key=lambda x: (x[0], -x[1]))[1]

    lora_by_key = {
        (r["model"], r["src"], r["tgt"], int(r["seed"]), int(r["n"])): r
        for r in score_rows if r["strategy"] == "lora"
    }
    icl_by_key: dict[tuple, list[dict]] = {}
    for r in score_rows:
        if r["strategy"] == "icl":
            icl_by_key.setdefault(
                (r["model"], r["src"], r["tgt"], int(r["seed"]), int(r["n"])), []
            ).append(r)

    boot_rows: list[dict[str, Any]] = []
    for key, lora_row in sorted(lora_by_key.items()):
        cands = icl_by_key.get(key, [])
        lora_vec = vectors_by_file.get(str(lora_row["file"]))
        if not cands or lora_vec is None:
            continue
        model, src, tgt, seed, n = key
        modes: list[tuple[str, dict]] = []
        k20 = [r for r in cands if int(r["k"]) == 20]
        if k20:
            modes.append(("k20", k20[0]))
        target_best_k = best_k_lookup.get(key)
        best_match = [r for r in cands if int(r["k"]) == target_best_k] if target_best_k else []
        best_row = best_match[0] if best_match else max(cands, key=lambda r: (float(r["comet"]), -int(r["k"])))
        modes.append(("best", best_row))

        for k_mode, icl_row in modes:
            icl_vec = vectors_by_file.get(str(icl_row["file"]))
            if icl_vec is None or len(icl_vec) != len(lora_vec):
                continue
            res = scoring.paired_bootstrap_means(
                lora_vec.tolist(), icl_vec.tolist(), n_boot=args.n_boot, seed=seed
            )
            boot_rows.append({
                "comet_model": args.comet_model,
                "model": model, "src": src, "tgt": tgt, "seed": seed, "n": n,
                "k_mode": k_mode, "icl_k": int(icl_row["k"]),
                "n_sents": res["n_sents"],
                "lora_comet": res["lora_score"],
                "icl_comet": res["icl_score"],
                "delta_comet": res["delta_score"],
                "ci_low": res["ci_low"],
                "ci_high": res["ci_high"],
                "p_value": res["p_value"],
                "significant": res["significant"],
                "direction": res["direction"],
            })

    if boot_rows:
        args.bootstrap_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.bootstrap_out, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COMET_BOOT_FIELDS)
            writer.writeheader()
            writer.writerows(boot_rows)
        log.info("wrote %d COMET bootstrap rows to %s", len(boot_rows), args.bootstrap_out)

    update_manual_codes_with_comet(
        config.ANALYSIS_DIR / "tables" / "error_manual_codes.csv",
        cache_dir,
        args.scores_csv,
    )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)
    sys.exit(main())
