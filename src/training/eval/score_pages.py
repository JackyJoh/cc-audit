"""
Scores two models on the general pages of a page file and prints the gap (A - B)
in loss per token. A negative gap means A did better. Used for the exploratory
near-copy test (data/nearheldout_text.py), not for the locked measures.

Scoring is perplexity.py's, piece by piece. Pages in the same near-copy group
aren't independent, so each resample redraws whole groups (pages sharing a
kept_id), RESAMPLES times. A page file without kept_id redraws single pages.

Each model's page totals are saved and reused, so rerunning only scores models
that have no saved totals. Outputs never match results.py's or compare.py's file
names, so neither picks them up.

--pages heldout checks this script against perplexity.py's general scores.

Runs in the eval environment (~/venvs/eval on HiPerGator), on a GPU, from the
repo folder. Needs no GPU if both models are already scored.

Usage:
  python -u src/training/eval/score_pages.py --a data/source/training/runs/0.6_seed1/final
      --b data/source/training/runs/0.9_seed1/final [--pages nearheldout] [--batch-size 8]

Reads (data/source/training/):
  <pages>.jsonl.gz                  the pages: id, text, and kept_id if grouped
  <pages>_tokens_<tokenizer>.npz    the pages tokenized, made on the first run

Outputs (data/source/training/evals/):
  <model name>_<pages>_pages.npz        each page's total loss and token count
  compare_<a>_vs_<b>_<pages>.json       the printed row

Prints: pages and groups, the largest group, then A, B, gap, its standard error
and the change in perplexity.
"""
import argparse
import gzip
import json
import math
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from benchmarks import TOKENIZER
from evaluate import OUT, get_model_name
from perplexity import (DATA, GENERAL, NO_BUCKET, RESAMPLES, SEED, load_tokens,
                        make_pieces, score_pieces)


# each page's group, as an index from 0; its kept_id if the page file has one
def load_groups(pages_name, ids):
    with gzip.open(f"{DATA}/{pages_name}.jsonl.gz", "rt", encoding="utf-8") as f:
        kept_of = {p["id"]: p.get("kept_id", p["id"]) for p in map(json.loads, f)}
    _, groups = np.unique([kept_of[i] for i in ids.tolist()], return_inverse=True)
    return groups


# one model's (loss, tokens) per page; reuses saved totals
def score_model(model_path, pages_name, offsets, tokens, pages, batch_size):
    path = f"{OUT}/{get_model_name(model_path)}_{pages_name}_pages.npz"
    if os.path.exists(path):
        print(f"using {path}")
        saved = np.load(path)
        if len(saved["loss"]) != len(pages):
            sys.exit(f"{path} has {len(saved['loss']):,} pages, not {len(pages):,}")
        return saved["loss"], saved["tokens"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).to(device).eval()
    slots = {"none": np.full(model.config.vocab_size, NO_BUCKET, dtype=np.intp)}

    pieces = make_pieces(offsets, tokens, pages)
    print(f"{get_model_name(model_path)}: {len(pages):,} pages, {len(pieces):,} pieces")
    loss, counts = score_pieces(model, pieces, slots, len(pages), batch_size, device)

    del model
    torch.cuda.empty_cache()

    page_loss, page_tokens = loss[0].sum(axis=1), counts[0].sum(axis=1)
    np.savez(path, loss=page_loss, tokens=page_tokens)
    print(f"saved {path}")
    return page_loss, page_tokens


# standard error of the gap, redrawing whole groups
def gap_error(loss_a, loss_b, tokens, groups):
    n_groups = groups.max() + 1
    totals = np.stack([np.bincount(groups, weights=w, minlength=n_groups)
                       for w in (loss_a, loss_b, tokens)])
    rng = np.random.default_rng(SEED)
    gaps = []
    for _ in range(RESAMPLES):
        times = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)
        a, b, n = totals @ times
        gaps.append((a - b) / n)
    return float(np.std(gaps, ddof=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="model A's folder")
    ap.add_argument("--b", required=True, help="model B's folder")
    ap.add_argument("--pages", default="nearheldout", help="page file name, without .jsonl.gz")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    ids, page_groups, offsets, tokens = load_tokens(TOKENIZER, args.pages)
    pages = np.flatnonzero(page_groups == GENERAL)
    groups = load_groups(args.pages, ids[pages])

    loss_a, page_tokens = score_model(args.a, args.pages, offsets, tokens, pages, args.batch_size)
    loss_b, _ = score_model(args.b, args.pages, offsets, tokens, pages, args.batch_size)

    total = page_tokens.sum()
    a, b = loss_a.sum() / total, loss_b.sum() / total
    error = gap_error(loss_a, loss_b, page_tokens, groups)
    change = 100 * (math.exp(a - b) - 1)
    largest = int(np.bincount(groups).max())

    name_a, name_b = get_model_name(args.a), get_model_name(args.b)
    print(f"\nA = {name_a}, B = {name_b}, {args.pages}: {len(pages):,} pages in "
          f"{groups.max() + 1:,} groups, largest {largest:,}\n")
    print(f"{'A':>9} {'B':>9} {'gap':>9} {'+/-':>8} {'perplexity':>10}")
    print(f"{a:9.4f} {b:9.4f} {a - b:9.4f} {error:8.4f} {change:9.2f}%")

    out = f"{OUT}/compare_{name_a}_vs_{name_b}_{args.pages}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"a": name_a, "b": name_b, "pages": args.pages, "n_pages": len(pages),
                   "n_groups": int(groups.max() + 1), "largest_group": largest,
                   "loss_a": a, "loss_b": b, "gap": a - b, "error": error,
                   "perplexity_change_percent": change}, f, indent=2)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
