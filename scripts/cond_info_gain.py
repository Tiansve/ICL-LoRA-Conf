"""Compute generation-free Conditional Information Gain (IG) on the dev split.

For each sentence pair (X_i, Y_i) in dev:
- NLL(Y_i): bare target NLL conditioned on BOS.
- NLL(Y_i | X_i): teacher-forced NLL over the exact target tokens Y_i given the
  shared zero-shot translation prompt Prompt(X_i).
- cond_ig = mean_i(NLL(Y_i) - NLL(Y_i | X_i))
- cond_ig_norm = mean_i((NLL(Y_i) - NLL(Y_i | X_i)) / NLL(Y_i))
- cond_info_parity = mean_i(NLL(Y_i) / NLL(Y_i | X_i))
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, PreTrainedTokenizerBase

from lrmt import config, data, generate, prompt
from lrmt.config import Language, ModelSpec

log = logging.getLogger("cond_info_gain")

FIELDS = [
    "model", "split", "src", "name", "role", "tgt", "n_sents",
    "cond_ig", "cond_ig_norm", "cond_ig_corpus", "cond_info_parity",
    "tgt_nll_mean", "cond_nll_mean",
]


def prefix_token_id(tokenizer: PreTrainedTokenizerBase) -> int:
    if tokenizer.bos_token_id is not None:
        return int(tokenizer.bos_token_id)
    eot_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    if isinstance(eot_id, int) and eot_id != tokenizer.unk_token_id:
        return eot_id
    if tokenizer.eos_token_id is not None:
        return int(tokenizer.eos_token_id)
    raise ValueError("tokenizer has no bos_token_id, <|endoftext|>, or eos_token_id")


def encode_target_tokens(tokenizer: PreTrainedTokenizerBase, texts: Sequence[str]) -> list[list[int]]:
    encoded: list[list[int]] = [tokenizer.encode(t, add_special_tokens=False) for t in texts]
    if any(not ids for ids in encoded):
        raise ValueError("a non-empty target sentence encoded to zero tokens")
    return encoded


def build_conditioned_spans(
    tokenizer: PreTrainedTokenizerBase,
    spec: ModelSpec,
    src_code: str,
    tgt_code: str,
    src_texts: Sequence[str],
    tgt_token_batches: Sequence[list[int]],
) -> list[tuple[list[int], int]]:
    """Return (full_token_ids, target_start_index) for each parallel pair."""
    msgs = [prompt.build_messages(src_code, tgt_code, s) for s in src_texts]
    prompt_batches = generate.prepare_prompt_ids_batch(tokenizer, spec, msgs)
    return [(p_ids + r_ids, len(p_ids)) for p_ids, r_ids in zip(prompt_batches, tgt_token_batches)]


@torch.inference_mode()
def score_spans_transformers(
    model: Any,
    pad_id: int,
    device: str,
    spans: Sequence[tuple[list[int], int]],
    *,
    batch_size: int,
) -> list[float]:
    nlls: list[float] = []
    for start in range(0, len(spans), batch_size):
        chunk = spans[start : start + batch_size]
        max_len = max(len(seq) for seq, _ in chunk)
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        loss_mask = torch.zeros((len(chunk), max_len - 1), dtype=torch.float32, device=device)

        for row_idx, (seq, tgt_start) in enumerate(chunk):
            slen = len(seq)
            input_ids[row_idx, :slen] = torch.tensor(seq, dtype=torch.long, device=device)
            attention_mask[row_idx, :slen] = 1
            loss_mask[row_idx, tgt_start - 1 : slen - 1] = 1.0

        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = input_ids[:, 1:]
        token_nll = F.cross_entropy(shift_logits.transpose(1, 2), shift_labels, reduction="none")
        sent_nll = (token_nll * loss_mask).sum(dim=1).cpu().tolist()
        nlls.extend(float(v) for v in sent_nll)
    return nlls


def score_spans_vllm(llm: Any, spans: Sequence[tuple[list[int], int]]) -> list[float]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    sampling_params = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
    prompts = [TokensPrompt(prompt_token_ids=seq) for seq, _ in spans]
    outputs = llm.generate(prompts, sampling_params, use_tqdm=False)

    nlls: list[float] = []
    for (seq, tgt_start), out in zip(spans, outputs):
        plogprobs: Any = out.prompt_logprobs
        if plogprobs is None or len(plogprobs) != len(seq):
            raise RuntimeError("vLLM did not return full prompt_logprobs")
        nll = 0.0
        for pos in range(tgt_start, len(seq)):
            tok_id = seq[pos]
            entry = plogprobs[pos]
            if entry is None or tok_id not in entry:
                raise RuntimeError(f"missing logprob for token {tok_id} at pos {pos}")
            nll -= float(entry[tok_id].logprob)
        nlls.append(nll)
    return nlls


def resolve_langs(tokens: list[str], split: str) -> list[Language]:
    if tokens == ["all"]:
        langs: list[Language] = []
        for lang in config.source_languages(include_heldout=True, include_external=True):
            if lang.role == "external" and not data.flores_path(lang.code, split).is_file():
                log.info("skipping un-downloaded external language %s", lang.code)
                continue
            langs.append(lang)
        return langs
    if tokens == ["sources"]:
        return config.source_languages(include_heldout=False)
    if tokens == ["external"]:
        return config.external_languages()
    if tokens == ["pilot"]:
        return [config.language(c) for c in config.pilot_codes()]
    return [config.language(c) for c in tokens]


def targets_for_model(model_key: str, tgt_tokens: list[str] | None) -> list[str]:
    if tgt_tokens:
        for t in tgt_tokens:
            config.language(t)
        return list(tgt_tokens)
    return [lang.code for lang in config.target_languages()]


def build_row(
    model_key: str,
    split: str,
    src_lang: Language,
    tgt_code: str,
    tgt_nlls: Sequence[float],
    cond_nlls: Sequence[float],
) -> dict[str, str | int | float]:
    if min(tgt_nlls) <= 0 or min(cond_nlls) <= 0:
        raise ValueError(f"{src_lang.code}->{tgt_code}: encountered non-positive NLL")
    diffs = [t - c for t, c in zip(tgt_nlls, cond_nlls)]
    norms = [(t - c) / t for t, c in zip(tgt_nlls, cond_nlls)]
    ratios = [t / c for t, c in zip(tgt_nlls, cond_nlls)]
    return {
        "model": model_key,
        "split": split,
        "src": src_lang.code,
        "name": src_lang.name,
        "role": src_lang.role,
        "tgt": tgt_code,
        "n_sents": len(tgt_nlls),
        "cond_ig": round(statistics.fmean(diffs), 4),
        "cond_ig_norm": round(statistics.fmean(norms), 4),
        "cond_ig_corpus": round((sum(tgt_nlls) - sum(cond_nlls)) / sum(tgt_nlls), 4),
        "cond_info_parity": round(statistics.fmean(ratios), 4),
        "tgt_nll_mean": round(statistics.fmean(tgt_nlls), 2),
        "cond_nll_mean": round(statistics.fmean(cond_nlls), 2),
    }


def upsert_rows(path: Path, new_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    if path.is_file():
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                merged[(row["model"], row["split"], row["src"], row["tgt"])] = row
    for row in new_rows:
        merged[(str(row["model"]), str(row["split"]), str(row["src"]), str(row["tgt"]))] = dict(row)
    return list(merged.values())


def main() -> int:
    splits = list(config.data_spec().splits)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=config.main_model_keys())
    parser.add_argument("--langs", nargs="+", default=["all"])
    parser.add_argument("--tgts", nargs="*", default=None, help="target codes (default: cmn_Hans + eng_Latn for Qwen3)")
    parser.add_argument("--split", default="dev", choices=splits)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
    parser.add_argument("--out", type=Path, default=config.INDICATOR_DIR / "cond_info_gain.csv")
    args = parser.parse_args()

    try:
        specs = [config.model_spec(k) for k in args.models]
        src_langs = resolve_langs(args.langs, args.split)
        all_tgts = list(dict.fromkeys(t for sp in specs for t in targets_for_model(sp.key, args.tgts)))
    except KeyError as e:
        parser.error(str(e))

    req_codes = list(dict.fromkeys(all_tgts + [lang.code for lang in src_langs]))
    texts_all = data.load_parallel(req_codes, args.split)
    n_total = len(next(iter(texts_all.values())))
    n_eval = min(args.limit, n_total) if args.limit is not None else n_total
    texts = {c: s[:n_eval] for c, s in texts_all.items()}

    backend = args.backend
    if backend == "auto":
        try:
            import vllm  # noqa: F401

            backend = "vllm" if torch.cuda.is_available() else "transformers"
        except ImportError:
            backend = "transformers"

    rows: list[dict[str, Any]] = []
    for spec in specs:
        tgts = targets_for_model(spec.key, args.tgts)
        tokenizer = generate.load_tokenizer(spec)
        bos_id = prefix_token_id(tokenizer)
        log.info("computing conditional IG for %s (%s, %d sents, backend=%s)...", spec.key, args.split, n_eval, backend)

        if backend == "vllm":
            from vllm import LLM

            llm = LLM(
                model=spec.hf_id,
                revision=spec.revision,
                dtype="bfloat16",
                max_model_len=4096,
                gpu_memory_utilization=0.90,
            )
            score_fn = lambda sp: score_spans_vllm(llm, sp)  # noqa: E731
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            tdtype = torch.bfloat16 if device == "cuda" else torch.float32
            bs = 8 if device == "cuda" else 1
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    spec.hf_id, revision=spec.revision, dtype=tdtype, local_files_only=True
                )
            except OSError:
                model = AutoModelForCausalLM.from_pretrained(
                    spec.hf_id, revision=spec.revision, dtype=tdtype
                )
            model = model.to(device)
            model.eval()
            pad_id = int(tokenizer.pad_token_id or tokenizer.eos_token_id or 0)
            score_fn = lambda sp: score_spans_transformers(model, pad_id, device, sp, batch_size=bs)  # noqa: E731

        for tgt_code in tgts:
            tgt_toks = encode_target_tokens(tokenizer, texts[tgt_code])
            bare_spans = [([bos_id] + r_ids, 1) for r_ids in tgt_toks]
            tgt_nlls = score_fn(bare_spans)
            log.info("  %s bare %-9s mean_NLL=%.2f", spec.key, tgt_code, statistics.fmean(tgt_nlls))

            for src_lang in src_langs:
                if src_lang.code == tgt_code:
                    continue
                cond_spans = build_conditioned_spans(
                    tokenizer, spec, src_lang.code, tgt_code, texts[src_lang.code], tgt_toks
                )
                cond_nlls = score_fn(cond_spans)
                row = build_row(spec.key, args.split, src_lang, tgt_code, tgt_nlls, cond_nlls)
                rows.append(row)
                log.info(
                    "  %s %s->%s cond_NLL=%.2f IG=%.2f IG_norm=%.4f",
                    spec.key, src_lang.code, tgt_code,
                    float(row["cond_nll_mean"]), float(row["cond_ig"]), float(row["cond_ig_norm"]),
                )

    final_rows = upsert_rows(args.out, rows) if args.limit is None else rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(final_rows)

    log.info("wrote %d rows to %s", len(final_rows), args.out)
    if backend == "vllm":
        # Avoid vLLM V1 C++/ZMQ teardown GIL abort (SIGABRT 134) during Python 3.12 finalization.
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)
    sys.exit(main())
