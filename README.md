# How strict should near-duplicate removal be?

This project (repo `cc-legal-audit`) trains small language models where the only difference is the MinHash near-duplicate threshold of their training data, 0.6 or 0.9, at the same compute, and measures what changes in the model. A first study checked what the threshold does to the data itself: topic variety in legal versus general web pages.

## Main result (seed 1, pending seed 2)

Two ~401M models trained on the same compute, one on 0.6 data and one on 0.9 ([details](src/training/README.md#results-seed-1)):

- The 0.6 model has 2.4% lower perplexity on unseen web pages, about 60 times the error from page sampling. The gap is the same on legal and general pages.
- Its edge is biggest on the rarest tokens and gone on the most common ones.
- Benchmarks show no measurable difference.
- On repeated text neither model saw (near-copies of the held-out pages), neither model is better, so keeping more near-copies gave 0.9 no edge on repeated text in general (exploratory).

## Motivation

Standard LLM pre-training pipelines apply a uniform Jaccard similarity threshold (typically 0.8 on 13-grams) inherited from Gopher without empirical validation. How strict to be is a trade-off: a stricter threshold removes more pages, a looser one keeps more near-copies. With compute held fixed, does that choice change what a model learns?

## How it was done

1. Sample a Common Crawl snapshot (CC-MAIN-2026-12): 26,776 WARC files, evenly across all 100 segments. Filter: English only, a URL blocklist, Gopher quality and repetition rules, C4's lorem-ipsum and curly-bracket rules, then exact copies (same URL or same text) removed. Exact copies count as filtering, not deduplication
2. Run MinHash fuzzy dedup at Jaccard thresholds 0.6, 0.7, 0.8, 0.9: 128 hashes on word 13-grams, LSH with 32 bands of 4, every candidate pair checked by exact Jaccard, near-duplicate groups by connected components
3. Train ~401M Llama-style models on the 0.6 and 0.9 data, 2 seeds each, all on the same 60.8B tokens of compute
4. Score them on 52,000 held-out pages neither saw (perplexity, and loss split by token rarity) and 9 benchmarks. A difference counts only if it is bigger than the gap between seeds

Model setup, measures and full results: [`src/training/README.md`](src/training/README.md).

## Data

26,776 WARC files from CC-MAIN-2026-12, spread evenly across all 100 segments: 99,415,529 pages after filtering, 86,301,929 after exact copies (86,251,825 general, 50,104 legal).

Near-duplicates removed:

| Threshold | General | Legal |
|---|---|---|
| 0.6 | 11.4% | 6.5% |
| 0.7 | 8.8% | 5.2% |
| 0.8 | 6.0% | 3.9% |
| 0.9 | 3.0% | 2.2% |

Built in ~55 h on one HiPerGator job of 32 CPUs + 1 RTX 6000. Per-step timings and how they were measured: [`src/corpus/README.md`](src/corpus/README.md).

## Side study: topic variety in legal vs general pages

**Hypothesis:** legal text has constrained vocabulary and structural conventions that inflate n-gram similarity, so dedup would remove distinct legal pages and cost legal more topic variety than general web pages. DCLM noted domain-level effects as an open problem. **The full run does not support it.**

**Method:** every page gets one topic label, fit once per bucket (bge-small-en-v1.5 embeddings, BERTopic) and then frozen: 218 general and 283 legal topics at the finest of three levels. After each threshold, topics are counted again with the same labels and compared with removing the same number of pages at random.

**Legal pages** carry the text of a statute, bill, regulation, filing or court opinion from a primary source. A classifier cascade (a TF-IDF screen, then the [Laya](https://huggingface.co/convaiinnovations/laya) model at 0.85) finds them, with hand-checked precision 95% CI [0.978, 1.0]; about 0.05% of pages are legal. Details: [`src/classifier/README.md`](src/classifier/README.md).

**MinHash pilot:** before the full run, among 110 hand-checked pairs a 0.7 threshold would remove, 50% of legal pairs were distinct content against 19% of a control, mostly from one statute publisher. Result: go. Details: [`src/corpus/minhash_pilot/README.md`](src/corpus/minhash_pilot/README.md).

**Results:**

- Dedup removes fewer legal pages than general ones at every threshold (6.5% vs 11.4% at 0.6, table above).
- Topic variety is measured as "effective topics": roughly, how many topics the pages are spread across, weighted by size. Before dedup, at the finest of the three topic levels (218 general topics, 283 legal), it is 166.8 for general pages and 194.3 for legal.
- After dedup, topic variety moves (up or down) by less than 1.5% for both, at every threshold. No topic disappears.
- Each change is compared with removing the same number of pages at random. Measured that way, legal loses up to 0.8 percentage points less variety than general at the finest level, and up to 0.5 points more at the broadest (14 general, 18 legal topics); the middle level falls in between. Neither consistently loses more.

The threshold barely changes the data's topic variety, which led to the main study: does it change the model?

## Code

```
src/
  training/    the main study: token data, model training, evaluation
  corpus/      the full run: sourcing + filters, labeling, MinHash dedup, topics + entropy, the MinHash pilot
  classifier/  legal-document classifier: sourcing, labels, model, validation
  common/      shared Common Crawl access: Athena querying, WARC fetch/extract
jobs/          HiPerGator batch scripts
```

Details in [`src/training/README.md`](src/training/README.md), [`src/corpus/README.md`](src/corpus/README.md) (the full run and its timings) and [`src/classifier/README.md`](src/classifier/README.md).

## Paper
University of Florida undergraduate research.
