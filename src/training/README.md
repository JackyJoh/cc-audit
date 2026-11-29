# training

Trains small language models on the full run's pages and compares them: the main study described in the [top-level README](../../README.md). The only thing that differs between models is the dedup threshold of their training data.

**Status (2026-11-29): both seeds trained and evaluated.** Seed 1 was evaluated by 2026-11-07, seed 2 by 2026-11-10. [Results](#results).

## The question

How does the dedup threshold change what a model learns? The full run showed that dedup barely changes topic variety in the data ([side study](../../README.md#side-study-topic-variety-in-legal-vs-general-pages)); this step asks whether it changes the model.

- **Thresholds:** 0.6 and 0.9, the ends of the full run's sweep, using its `dedup/removed_<t>.npy`.
- **Seeds:** 2 models per threshold, 4 in all. A difference counts only if it is bigger than the gap between seeds.
- **Same for every model:** architecture, size, tokenizer, training tokens and settings. Only the pages differ.

## What is measured

| Measure | What it shows |
|---|---|
| Held-out perplexity | how well the model predicts unseen text, overall and on the legal pages |
| Rare-token held-out loss | the same, split by how rare each token is in training |
| Benchmarks | general ability: HellaSwag, WinoGrande, LAMBADA, ARC-Easy, SciQ, BoolQ, PIQA, Social IQa, OpenBookQA, all 0-shot |

**Headline measure (chosen 2026-11-05, before any evaluation on a final model):** held-out perplexity. Rare-token held-out loss and the benchmarks are secondary.

### How scores are computed

- **Perplexity:** e^(average loss per token). Overall loss weights general and legal pages by their share of the pages kept at 0.6 (99.94% and 0.06%), since the held-out set oversamples legal pages. General and legal are also reported alone.
- **Long pages:** cut into pieces of at most 2,048 tokens, with no overlap. Pages are scored independently.
- **Benchmarks:** `acc_norm` where a task has it, otherwise `acc`.
- **Comparing models:** gap = model A − model B. For perplexity and rare-token loss, its error comes from redrawing the same pages for both models, 1,000 times. For benchmarks it's √(error A² + error B²).

### Rare-token held-out loss

**Hypothesis:** with both models trained on the same compute budget (same model size and number of tokens), a stricter dedup threshold replaces near-duplicate tokens with tokens from unique pages. This improves held-out loss on rare tokens while leaving loss on common tokens unchanged.

**Buckets:** token types sorted by their count in train_0.6 and cut into 10 buckets of equal text share. Both training sets stem from it (train_0.9 is train_0.6 plus extra pages). As a robustness check, the buckets are redone from train_0.9's counts.

**Mechanism check (2026-11-05, before any model was scored):** counting each token type in train_0.6 and in train_0.9 × 0.926 (the share of train_0.9 its run reads) showed 0.6 doesn't see rare tokens more often: the count ratio stays between 0.989 and 1.011 across buckets. So a null was expected, and this measure isn't the headline. The effect showed up anyway ([table](#rare-token-loss)). A likely reason is that 0.6 sees rare tokens in more varied surroundings, not more often; single-token counts can't see that. This is an explanation, not something tested.

"Token" means the tokenizer's subword pieces, not whole words.

## Results

A = 0.6, B = 0.9, gap = A − B. `+/-` is a standard error. For perplexity and rare-token loss it covers which pages were drawn, not training noise between runs; the gap between seeds covers that.

### Held-out perplexity (headline)

| Group | Seed | Loss A | Loss B | Gap | +/- | Perplexity A | Perplexity B | Perplexity change |
|---|---|---|---|---|---|---|---|---|
| Overall | 1 | 2.3992 | 2.4231 | −0.0239 | 0.0004 | 11.01 | 11.28 | −2.36% |
| Overall | 2 | 2.3947 | 2.4183 | −0.0236 | 0.0004 | 10.96 | 11.23 | −2.34% |
| Legal | 1 | 1.9462 | 1.9699 | −0.0238 | 0.0008 | 7.00 | 7.17 | −2.35% |
| Legal | 2 | 1.9403 | 1.9662 | −0.0259 | 0.0007 | 6.96 | 7.14 | −2.55% |

Gap between seeds (seed 1 − seed 2, overall loss):

| Model | Gap | +/- |
|---|---|---|
| 0.6 | +0.0045 | 0.0002 |
| 0.9 | +0.0048 | 0.0002 |

Perplexity change = e^gap − 1, so negative means 0.6 is lower. The 0.6 vs 0.9 gap is about 5 times the gap between seeds, with the same sign in both seeds. General alone is the same as overall to 4 decimals, since it gets 99.94% of the weight.

### Rare-token loss

Buckets from train_0.6's counts, 0 = rarest. Errors are 0.0003 to 0.0011.

| Bucket | Gap, seed 1 | Gap, seed 2 | Change, seed 1 | Change, seed 2 |
|---|---|---|---|---|
| 0 | −0.0443 | −0.0364 | −4.34% | −3.58% |
| 1 | −0.0396 | −0.0337 | −3.88% | −3.32% |
| 2 | −0.0363 | −0.0322 | −3.57% | −3.16% |
| 3 | −0.0324 | −0.0301 | −3.19% | −2.97% |
| 4 | −0.0253 | −0.0278 | −2.50% | −2.75% |
| 5 | −0.0165 | −0.0210 | −1.64% | −2.08% |
| 6 | −0.0143 | −0.0172 | −1.42% | −1.70% |
| 7 | −0.0109 | −0.0132 | −1.08% | −1.31% |
| 8 | −0.0196 | −0.0152 | −1.94% | −1.51% |
| 9 | +0.0009 | −0.0103 | +0.09% | −1.02% |

0.6's edge is biggest on the rarest tokens in both seeds and shrinks toward common ones. On bucket 9 the seeds disagree, and 0.9's two seeds differ by 0.0100 there, so there is no claim on the most common tokens. Buckets from train_0.9's counts agree (bucket 0 −4.37% and −3.62%).

### Benchmarks

0-shot, positive gap = 0.6 better. `+/-` is about the same in both seeds.

| Task | Metric | Gap, seed 1 | Gap, seed 2 | +/- |
|---|---|---|---|---|
| HellaSwag | acc_norm | +0.0110 | +0.0068 | 0.0070 |
| WinoGrande | acc | −0.0071 | +0.0055 | 0.0199 |
| LAMBADA | acc | +0.0109 | +0.0140 | 0.0095 |
| ARC-Easy | acc_norm | +0.0126 | +0.0059 | 0.0145 |
| SciQ | acc_norm | −0.0130 | +0.0140 | 0.0211 |
| BoolQ | acc | +0.0135 | +0.0771 | 0.0122 |
| PIQA | acc_norm | −0.0092 | +0.0131 | 0.0151 |
| Social IQa | acc | +0.0005 | −0.0005 | 0.0156 |
| OpenBookQA | acc_norm | +0.0200 | +0.0280 | 0.0293 |

0.6 is ahead on 6 of 9 in seed 1 and 8 of 9 in seed 2. Only BoolQ in seed 2 passes 2 times its error, but it doesn't repeat in seed 1, and 0.9's own BoolQ score moved 0.058 between seeds. Other seed-to-seed swings reach 0.019, about the size of the gaps. No measurable difference.

### Exploratory: near-copies of held-out pages

- **Why:** held-out pages come from pages kept at 0.6, so repeated pages are underrepresented in them ([Training data](#training-data)). 0.9 might be better on repeated text, and the held-out pages couldn't show it.
- **Pages:** every general page that 0.6 dedup removed as a near-copy of a held-out page: 5,596 pages. Neither model trained on them or on anything in their group.
- **Error:** redraws whole near-copy groups, since pages in one group aren't independent.

| Seed | Loss A | Loss B | Gap | +/- | Perplexity change |
|---|---|---|---|---|---|
| 1 | 1.7299 | 1.7359 | −0.0060 | 0.0347 | −0.60% |
| 2 | 1.7277 | 1.7293 | −0.0016 | 0.0319 | −0.16% |

The pages fall in 1,276 groups, and the largest has 538 pages, so a few big groups dominate and the error is large. 0.9 shows no advantage on repeated text it hadn't seen in either seed, but this test can't rule out a gap of up to about 7% perplexity either way.

A second check, pages removed at 0.9 whose kept near-copy is in training, was previewed on 2,500 pages and dropped. 0.9 wins it by how the pages are picked (it trained on near-copies of them), so it isn't a finding on its own. Next to the test above it shows where 0.9's edge stops: about 20% lower perplexity on near-copies of pages it trained on, and none detected on near-copies of pages it never saw, where an edge that large is ruled out.

## What it means

**Claim:** with compute held fixed, stricter dedup (0.6 vs 0.9) lowered perplexity on unseen web pages by 2.3 to 2.4% in both seeds, about 5 times the gap between seeds, most on rare tokens, with no measurable benchmark change. On repeated pages from groups neither model saw, 0.9 showed no advantage in either seed, though that test is too noisy to rule out a small one. This suggests 0.9's extra near-copies help mainly on text close to what it trained on (exploratory).

**Likely why:** 0.9 spends about 7% of the same budget on near-copies, where 0.6 spends it on distinct text. The results fit this but don't prove it.

**Why the gap is small:**
- Only about 7.4% of the token stream differs between the two models.
- Exact copies and the closest near-copies (above 0.9) are gone from both.
- One pass, so neither model repeats anything many times.

**What could show a bigger gap (future work, all need new training):** no dedup vs 0.6; a smaller corpus seen many times at the same compute, sampled by whole near-copy groups; dedup at the paragraph level.

## Setup

| Piece | Choice | Why |
|---|---|---|
| Model | Llama-style decoder (`LlamaForCausalLM`, Hugging Face `transformers`), ~401M parameters | SmolLM2-360M's shape with 36 layers instead of 32 |
| Training settings | Pythia-410M's (Biderman et al., 2023): 2M tokens per update, peak learning rate 3e-4, cosine decay to 10% | a published recipe for this size |
| Training length | 28,990 updates, 60.8B tokens, ~152 tokens per parameter | compute-matched: all of train_0.6's tokens once, and the same number from train_0.9, which is 92.6% of it, in random chunks |
| Tokenizer | SmolLM2's (49,152 tokens) | built for English web text; never trained on either threshold's pages |
| Training loop | Hugging Face `Trainer`, AdamW, bf16 | checkpoints and resumes without custom code |
| Attention | PyTorch's built-in | no install; same results as FlashAttention |
| Benchmarks | EleutherAI `lm-evaluation-harness` 0.4.13 | the most widely used benchmark tool |

## Compute

One B200 per model. Jobs resume from the last checkpoint, which is saved every 500 updates; the last 2 are kept.

| Measured | Value |
|---|---|
| Speed, reading the token file from /orange | 19.7 to 35 s per update; the GPU sat idle waiting for data |
| Speed, reading a copy on the node's own disk | 13.4 to 13.7 s per update |
| Copying train_0.6.bin (114 GiB) to the node's disk | 110 s |
| Wall time per model, seed 1 | about 119.5 h, including the slow first stretch and work redone after a resume |
| Pulling the held-out pages' text (`heldout_text.py`, 16 workers) | about 5 min |

Both seeds were evaluated on an RTX 5070 Ti; time not measured. `jobs/eval.sh` runs evaluation on an L4 instead, also not measured.

## Training data

Each threshold's pages are tokenized once and written as one file of token IDs (2 bytes each), with an end-of-page ID between pages. Training reads it in chunks of 2,048 IDs, in random order.

Held-out pages (50,000 general, 2,000 legal, kept at 0.6) are left out of both files. Near-copies of them that 0.9 kept are also dropped from train_0.9, so neither model has seen a held-out page. Since the held-out pages come from pages kept at 0.6, repeated pages are underrepresented; the [exploratory test](#exploratory-near-copies-of-held-out-pages) checks those separately.

## Code

**`data/`**
- `heldout.py` picks the held-out pages.
- `heldout_text.py` pulls their text into one file.
- `nearheldout_text.py` pulls the text of their near-copies, for the exploratory test.
- `tokenize_pages.py` writes each threshold's token file.
- `count_tokens.py` counts each token ID in one token file.
- `rarity_buckets.py` sorts token IDs into rarity buckets and prints the mechanism check.

**`train/`**
- `throughput.py` is the speed test on one GPU.
- `train.py` trains one model.

**`eval/`**
- `evaluate.py` runs tests on one model and saves the scores.
- `benchmarks.py` holds the benchmark test.
- `perplexity.py` holds the perplexity and rare-token test.
- `results.py` prints the saved scores as one table.
- `compare.py` prints the gap between two models, score by score.
- `score_pages.py` scores two models on another page file and prints the gap, for the exploratory test.

Batch scripts are in [`jobs/`](../../jobs/): `tokenize.sh`, `throughput.sh`, `train.sh`, `eval.sh`.
