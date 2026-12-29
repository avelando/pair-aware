# Experimental protocol

Status: **draft under revision** (STEP-019 onward, see `docs/review.md`). It becomes binding when STEP-029 freezes it and records the commit.

## Data unit

A processed corpus is a table of examples. Every `pair_id` has exactly two rows: one positive (label 1) and one negative (label 0). `group_id` joins pairs that share a source and never crosses partitions. When a source has several counterparts, one is retained by a deterministic rule recorded in the corpus manifest, so every text is seen equally often under every strategy.

Author-provided partitions are used when they keep pairs intact. Otherwise a 70/10/20 split is drawn over groups with split seed 42. Partitions are fixed; experiment seeds never change them.

## Seeds

`13, 21, 42, 73, 101`, shared by all compared conditions. The seed controls initialization, dropout, batch order, random pairing and reduced-data subsets.

## Training strategies

| Strategy | Pair table | Batches |
|---|---|---|
| `individual` | none | 16 shuffled texts |
| `random` | one-to-one derangement; no original partners or same-group texts | 8 pairs = 16 texts |
| `similarity` | one-to-one assignment maximizing semantic similarity in training data; original partners and same-group texts excluded | 8 pairs = 16 texts |
| `real` | corpus pairs | 8 pairs = 16 texts |

All four process the same texts, once per epoch, with the same number of optimizer updates. Pair tables are fixed throughout a run. Excluding original partners from `similarity` prevents it from collapsing into `real` on counterfactual corpora; the overlap an unconstrained search would have is recorded.

## Objectives

`L = ce_weight * CE + relation_weight * R`. The relevance score of a text is `s = logit_positive - logit_negative`.

| Loss | R |
|---|---|
| `ce` | 0; with a pair strategy this is the batch-organization control |
| `margin` | `mean(max(0, m - (s_pos - s_neg)))` |
| `logistic` | `mean(softplus(-(s_pos - s_neg)))` |
| `contrastive` | supervised contrastive loss with temperature on L2-normalized `[CLS]` states of the batch |

`individual` uses `ce` only. Every text is scored from its own content only; texts are batched for speed, never joined. Joint-input models are outside the main matrix.

## Training budget

Fixed number of epochs, no early stopping, therefore equal updates across conditions. The epoch with the best validation macro-F1 is evaluated; ties go to lower validation cross-entropy, then the earlier epoch. The best state is kept in memory, not on disk.

Training uses BF16 autocast with FP32 weights, classification head and losses. Validation and test inference use FP32: in a check on Puntuguese validation, BF16 inference collapsed 570 scores into 506 distinct values and changed 2 decisions. The last batch of an epoch may be smaller; its size is the same for every strategy.

## Decision rule and metrics

The main decision threshold is `s > 0`; `s = 0` is predicted negative. Results with a threshold fitted on validation are reported separately for every method.

- Main metric: macro-F1. Also accuracy, macro and per-class precision/recall/F1, balanced accuracy, MCC, ROC-AUC and the confusion matrix.
- Pairwise Accuracy: mean over real pairs of 1 if `s_pos > s_neg`, 0.5 if equal, 0 otherwise. The strict version (ties count 0) and the tie count are also reported.
- Pair Exact Match: share of pairs with both members classified correctly.
- Score Margin: mean, median and sample standard deviation (`ddof=1`) of `s_pos - s_neg`, plus the mean margin on probabilities, which is comparable across model families.

All pair metrics use the real test pairs, whatever the training strategy.

Logistic regression, SVM and pairwise linear models do not depend on the seed by themselves. When all seeds give identical scores, their standard deviation is reported as `n/a`, not 0. With random pairing or reduced data the seed changes the training input, and the standard deviation is real.

## Exploratory and official runs

Exploratory runs load only train and validation and write to `artifacts/exploratory/`. Official runs require a frozen configuration and a clean Git tree, start from the pretrained weights and write to `results/official/`. Test partitions are loadable only in official mode.

## Known prior exposure

The Puntuguese pair-controlled test partition was evaluated by earlier versions of this repository (v1 to v3). Those results are not used for any decision here, but the partition is not strictly unseen by the project.

## Initial hyperparameters

Starting points from the supplied materials, to be adjusted only on train and validation (STEP-010).

| Parameter | Initial value | Source |
|---|---|---|
| Learning rate | 2e-5 (candidates 2e-5, 3e-5) | Portuguese pun studies; PairCFR BERT-base |
| Texts per batch | 16 (8 pairs) | PairCFR BERT-base |
| Weight decay, warmup ratio, gradient norm | 0.01, 0.1, 1.0 | Pair-controlled Puntuguese study |
| Contrastive temperature | 0.3 | PairCFR, sentiment |
| Contrastive relation weight | 2.33 with `ce_weight` 1, equal to a trade-off of 0.7 in PairCFR's convex form | PairCFR, sentiment |
| Ranking relation weight, margin | 1.0, 1.0 | Earlier version of this repository |
| TF-IDF | unigrams and bigrams, stopword removal | `liara-ifpi/soltando-puns` (MIT) |
| Random Forest | 100 trees, entropy, depth 15 | `liara-ifpi/soltando-puns` (MIT) |

## Corpora in the matrix

Decided on 2026-12-29 from the corpus audit, before any model was trained.

| Corpus | Role | Reason |
|---|---|---|
| `puntuguese` | main, Portuguese, counterfactual | |
| `fakebr` | main, Portuguese, topic pairs | Length-normalized version; the sentence-final punctuation artefact is documented in `docs/corpora.md` |
| `imdb_cad` | main, English, counterfactual | |
| `paradetox` | main, English, parallel | Model input is lowercased for every method because capitalization occurs only in the neutral class |
| `imdb_contrast` | evaluation only, for models trained on `imdb_cad` | Its original members repeat `imdb_cad` test texts; only the edited members are new |
| `faketruebr` | prepared, outside the main matrix | Word count alone separates the classes (ROC-AUC 0.91 after orienting the score), and many true texts are fact-checks of the paired claim |

Stored texts are never altered; lowercasing is applied when texts are passed to a model.

## Sequence length

Token percentiles on train and validation. No text of `puntuguese` or `paradetox` exceeds 64 tokens; the limit is 128. For `fakebr` and `imdb_cad` the limit is 512, which truncates 5.3% (BERTimbau) and 8.4% (mBERT) of `fakebr` texts and at most 0.1% of `imdb_cad` texts.
