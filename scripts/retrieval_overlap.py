"""Compute model-free BM25 and character 3-gram retrieval overlap on the dev split."""

from __future__ import annotations

import argparse
import csv
import logging
import statistics
import sys
from pathlib import Path
from typing import Any

from lrmt import config, data, pools, retrieval
from lrmt.config import Language

log = logging.getLogger("retrieval_overlap")

FIELDS = [
    "src", "name", "role", "n", "n_seeds",
    "bm25_top1", "bm25_k20", "char3_jaccard_top1", "char3_jaccard_k20",
]


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def evaluate_lang_pool(texts: list[str], seed: int, n: int, k: int = 20) -> dict[str, float]:
    pids = pools.load_pool(seed, n)
    pid_set = set(pids)
    pool_texts = [texts[i] for i in pids]
    ret = retrieval.BM25Retriever(pids, pool_texts, pool_texts)
    gram_sets = [set(retrieval.char_ngrams(t, n=3)) for t in texts]

    query_ids = [i for i in range(len(texts)) if i not in pid_set]
    leave_one_out = not query_ids
    if leave_one_out:
        query_ids = list(range(len(texts)))

    top1_bm25: list[float] = []
    topk_bm25: list[float] = []
    top1_jac: list[float] = []
    topk_jac: list[float] = []

    req_k = min(k + (1 if leave_one_out else 0), len(pids))
    for qid in query_ids:
        exs = ret.retrieve(texts[qid], req_k, seed=seed, query_id=qid)
        if leave_one_out:
            exs = [ex for ex in exs if ex.sent_id != qid]
        exs = exs[-min(k, len(exs)) :]
        if not exs:
            continue
        q_set = gram_sets[qid]
        j_scores = [jaccard(q_set, gram_sets[ex.sent_id]) for ex in exs]
        b_scores = [ex.score for ex in exs]
        top1_bm25.append(b_scores[-1])
        topk_bm25.append(statistics.fmean(b_scores))
        top1_jac.append(j_scores[-1])
        topk_jac.append(statistics.fmean(j_scores))

    return {
        "bm25_top1": statistics.fmean(top1_bm25),
        "bm25_k20": statistics.fmean(topk_bm25),
        "char3_jaccard_top1": statistics.fmean(top1_jac),
        "char3_jaccard_k20": statistics.fmean(topk_jac),
    }


def resolve_langs(tokens: list[str]) -> list[Language]:
    if tokens == ["all"]:
        out: list[Language] = []
        for lang in config.source_languages(include_heldout=True, include_external=True):
            if lang.role == "external" and not data.flores_path(lang.code, "dev").is_file():
                continue
            out.append(lang)
        return out
    if tokens == ["external"]:
        return config.external_languages()
    return [config.language(c) for c in tokens]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--langs", nargs="+", default=["all"])
    parser.add_argument("--out", type=Path, default=config.INDICATOR_DIR / "retrieval_overlap.csv")
    args = parser.parse_args()

    langs = resolve_langs(args.langs)
    texts_by_lang = data.load_parallel([lang.code for lang in langs], "dev")
    grid_by_n: dict[int, list[int]] = {}
    for seed, n in pools.pool_grid():
        grid_by_n.setdefault(n, []).append(seed)

    rows: list[dict[str, Any]] = []
    for lang in langs:
        texts = texts_by_lang[lang.code]
        for n, seeds in sorted(grid_by_n.items()):
            seed_stats = [evaluate_lang_pool(texts, s, n) for s in seeds]
            rows.append({
                "src": lang.code,
                "name": lang.name,
                "role": lang.role,
                "n": n,
                "n_seeds": len(seeds),
                "bm25_top1": round(statistics.fmean(m["bm25_top1"] for m in seed_stats), 4),
                "bm25_k20": round(statistics.fmean(m["bm25_k20"] for m in seed_stats), 4),
                "char3_jaccard_top1": round(statistics.fmean(m["char3_jaccard_top1"] for m in seed_stats), 4),
                "char3_jaccard_k20": round(statistics.fmean(m["char3_jaccard_k20"] for m in seed_stats), 4),
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    log.info("wrote %d rows to %s", len(rows), args.out)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)
    sys.exit(main())
