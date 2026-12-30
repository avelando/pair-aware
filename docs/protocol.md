# Experimental protocol

Status: **frozen on 2026-12-30**, before any official run. Rules for the exploratory phase were fixed when they were committed, before the runs they govern. The official part is fixed by `configs/official.lock.json` and `configs/official.manifest.json`, which record the commit and the hash of every input. Any later problem is documented as an incident and never corrected silently.

## Question

Does training on pairs of texts from opposite classes change the performance of a classifier that reads one text at a time? The protocol separates four possible sources of a difference: class balance of the batch, presence of a partner in the batch, correspondence between partners, and an objective that uses the pair.

No result is assumed. Control conditions are kept whatever their validation performance.

## Data unit

A processed corpus is a table of examples. Every `pair_id` has one positive (label 1) and one negative text (label 0). `group_id` joins related pairs and never crosses partitions. Partitions are fixed; experiment seeds never change them. Corpora, rules and counts are in `docs/corpora.md`.

| Corpus | Language | Relation between partners |
|---|---|---|
| `puntuguese` | Portuguese | counterfactual: minimal edit that removes the pun |
| `imdb_cad` | English | counterfactual: minimal edit that flips the sentiment |
| `paradetox` | English | parallel: neutral paraphrase of a toxic sentence |
| `fakebr` | Portuguese | topic: true article on the subject of a fake one |
| `imdb_contrast` | English | counterfactual, evaluation only, for models trained on `imdb_cad` |

The relations are not equivalent. Results are reported per corpus and never pooled across relation types. Different corpora may use different architectures, so differences between corpora are not attributable to language or relation alone.

## Training strategies

| Strategy | Partners | Batch of 16 texts |
|---|---|---|
| `individual` | none | shuffled texts; class proportion varies |
| `balanced` | none | 8 positives and 8 negatives drawn independently |
| `random` | fixed one-to-one derangement, no original partner or group | 8 pairs |
| `similarity` | fixed one-to-one assignment of maximum total semantic similarity, same exclusions | 8 pairs |
| `real` | corpus pairs | 8 pairs |
| `random_dynamic` | new derangement in every epoch | 8 pairs; candidate |
| `dissimilarity` | assignment of minimum total similarity, same exclusions | 8 pairs; candidate |

Under every strategy each training text is used once per epoch, with the same number and sizes of batches, updates, schedule and initial weights.

The candidates enter the official matrix only if they add a comparison that the others do not provide. The decision uses pair statistics and cost, not performance:

- `random_dynamic` differs from `balanced` only when the objective uses partners, because cross-entropy and SupCon see just the batch composition. It is considered for ranking objectives only.
- `dissimilarity` is included only if its mean partner similarity on development data lies more than half a standard deviation below that of `random` in at least three corpora.

## Objectives

`L = CE + w * R`, with `s = logit_positive - logit_negative` for one text.

| Name | R | Uses partners |
|---|---|---|
| `ce` | 0 | no |
| `margin` | `mean(max(0, m - (s_pos - s_neg)))` over the pairs | yes |
| `logistic` | `mean(softplus(-(s_pos - s_neg)))` over the pairs | yes |
| `contrastive` | supervised contrastive loss (SupCon) with temperature on normalized `[CLS]` states of the batch | no |

SupCon attracts texts of the same class and repels texts of opposite classes in the batch. It never reads which texts are partners, so a pair strategy affects it only through the batch composition. `individual` and `balanced` with SupCon are its controls.

## Comparisons

| Id | Question | Conditions |
|---|---|---|
| C1 | Batch balance | `individual`/`ce` and `balanced`/`ce` |
| C2 | Partner in the batch | `balanced`/`ce` and `random`, `similarity`, `real` with `ce` |
| C3 | Correspondence between partners | `random`, `similarity` and `real` under the same loss |
| C4 | Objective that uses the pair | `ce` and `margin`, `logistic` under the same pair strategy |
| C5 | SupCon with and without paired batches | `individual`, `balanced`, `random`, `similarity`, `real` with `contrastive` |
| C6 | Pairs in linear models | `tfidf_linear_svm` and `pairwise_linear_svm`; `tfidf_logreg` and `pairwise_logreg` |
| C7 | Amount of training data | the above at 10, 25, 50 and 100% |

`tfidf_rbf_svm`, `tfidf_random_forest` and `tfidf_ensemble` are conventional references of performance, not controls for the effect of pairs.

## Training budget

- 16 texts per batch, fixed number of epochs, no early stopping. The last batch may be smaller; its size is equal under every strategy.
- AdamW, weight decay 0.01, linear schedule with warmup 0.1, gradient norm 1.0. BF16 autocast with FP32 weights, head and losses; inference in FP32.
- The epoch with the best validation macro-F1 is evaluated; ties go to the lower validation cross-entropy, then to the earlier epoch.
- Totals of texts, tokens, updates and time are recorded for the whole run and, separately, up to the selected epoch.
- With a fixed number of epochs, smaller fractions receive fewer updates. Strategies stay comparable within a fraction; differences between fractions combine data and updates.

## Seeds and fractions

Exploratory seeds: 7, 11, 19. Official seeds: 13, 21, 42, 73, 101, shared by all conditions. A seed controls head initialization, dropout, batch order, random partners and reduced subsets. Strategies share the initial weights and the initial state of the dropout generator. Batches are padded to their longest text, so their widths, and with them the later dropout masks, differ between strategies. This variation is part of the variation between seeds.

Fractions of 10, 25, 50 and 100% of the training texts, nested for a seed. Whole groups are added in random order until the target number of texts is reached, so a subset exceeds it by at most one group, or by the few needed to keep pairs across groups possible. Validation and test never shrink. Nominal and effective percentages are recorded. Hyperparameters are tuned on the full training set and reused for the fractions.

## Decision, ranking and calibration

- **Decision.** The main rule is the natural threshold: positive if `s > 0`. Results with a threshold fitted on validation macro-F1 are reported separately. A fitted threshold is chosen once per model and applied unchanged to the internal and external test sets.
- **Classification metrics.** Macro-F1 (main), accuracy, precision, recall, F1 per class, balanced accuracy, MCC.
- **Ranking metrics**, independent of the threshold: ROC-AUC and Pairwise Accuracy. The main Pairwise Accuracy is strict: a pair counts only if `s_pos > s_neg`. The variant with half a point for ties and the number of ties are complementary.
- **Pair Exact Match:** both members of a pair classified correctly.
- **Score Margin:** `s_pos - s_neg` in the native scale of each model. Native scales of Transformers, SVMs, logistic regression, forests and ensembles are not comparable. The margin between probabilities is reported next to it, with the calibration of each family stated in `docs/methods.md`.
- Pair metrics always use the original pairs of the evaluated set, also for models trained on single texts.
- The Brier score describes the probabilities only.

## Collapsed training

Fine-tuning may collapse: the loss stays at its initial level and the model predicts one class. It happened once in the 408 runs of E2, with BERTimbau large on `puntuguese` (`random`, `margin`, w 1, m 2, seed 7), while the other five runs of the same setting trained normally.

Rule for official runs, fixed on 2026-12-30 before any of them: a collapsed run is a valid result. It is not repeated, replaced or excluded, and it enters every mean and standard deviation. The summary gives, for each condition, the number of runs that predict a single class on the evaluated set at the natural threshold (`single_class_runs`), so that the reader can recognise means affected by it. The exploratory rule that discards an unstable setting applies only to the choice of settings.

## Access to test data

- Test partitions are separate files in a directory that exploratory containers do not mount.
- Structural audits (duplicates, contradictions, overlap) run on all partitions with rules fixed beforehand. Lexical, surface, length, truncation and similarity analyses use train and validation only.
- Official mode opens a test file only after the preflight has verified: branch `main` equal to `origin/main`, clean tree, committed lock and manifest, hashes of configuration, code, corpora and lockfile, library versions, resources, and a passing test report for the same commit.
- The `puntuguese` test partition was evaluated by versions 1 to 3 of this repository, and the first cleaning audit computed surface statistics on all partitions. Neither is used for any choice here.

## Exploratory phase

Only train and validation. The selection metric is validation macro-F1 at the natural threshold, averaged over seeds. General rules:

- **Tie:** settings within 0.002 of the best mean are tied. Between models, the tie goes to the lower mean run time. Between settings, it goes to the one nearest the middle of the grid, adding the distances of all parameters in grid positions, then to the smaller values in the order in which the parameters are listed, with removal of stop words before keeping them.
- **Stability:** a setting is discarded if a run fails or predicts a single class in any seed. Standard deviations are reported with every choice.
- **Grid edge:** if the choice lies on an edge of a grid with three or more values, the grid is extended once by one value on that side: learning rate 1e-5 or 7e-5; weight of `margin` and `logistic` 0.25 or 4; weight of `contrastive` 0.25 or 4; C 0.01 or 100.
- **Application:** `tools/choose_settings.py` applies these rules to complete campaigns and writes the tables of `docs/selection/`.
- **Configurations:** `tools/build_configs.py` writes the E3 and official campaigns from the files of `docs/selection/`; a test compares them with the matrix below.
- **No repetition** of a search because its outcome is unfavourable to any strategy.

| Stage | Search | Conditions | Selection |
|---|---|---|---|
| E1 | Transformer and learning rate: BERTimbau base, BERTimbau large and mBERT for Portuguese; BERT base and mBERT for English; 2e-5, 3e-5, 5e-5 | `individual`/`ce`, 3 seeds | per corpus, the best rate of each model, then one model. BERTimbau large is chosen only if it exceeds the best of the other models by more than 0.005 |
| E2 | Relation parameters with the model and rate of E1: `margin` w 0.5, 1, 2 and m 1, 2; `logistic` w 0.5, 1, 2; `contrastive` w 0.43, 1, 2.33 and temperature 0.1, 0.3 | `random`, `similarity`, `real`; also `individual` for `contrastive`; seeds 7 and 11 | per corpus and loss, one setting for all strategies: highest mean over the strategies, including `individual` for `contrastive` |
| E3 | Candidate strategies and controls with the chosen settings, in the losses they have in the official matrix, seeds 7 and 11 | `balanced`, `random_dynamic`, `dissimilarity` | descriptive; inclusion follows the rules above |
| E4 | Traditional models: n-grams (1,1), (1,2); stop words kept or removed; C 0.1, 1, 10; forest depth 15, 50 | all seven models | per corpus. An individual linear model and its relational counterpart share one setting: the highest mean of the individual score and the mean relational score over strategies |
| E5 | Relational loss for reduced data | results of E2 | the loss among `margin`, `logistic` and `contrastive` with the highest mean over corpora of its selected setting; if `contrastive`, its `individual` control is added |

Search ranges follow the literature: learning rates and `[CLS]` representation from CAD and PairCFR; SupCon weight written as `w = λ / (1 - λ)` for PairCFR's trade-off λ of 0.3, 0.5 and 0.7, with temperature near its value for sentiment, 0.3; `logistic` is the RankNet cost; TF-IDF and forest settings from the pun detection ensemble.

## Official matrix

Fixed on 2026-12-29, during E2 and before any of its results was read. It depends on E2 only through the parameter values and `R`, the loss chosen for reduced data by E5.

Transformers, one architecture per corpus, five seeds:

| Data | Loss | Strategies |
|---|---|---|
| 100% | `ce` | `individual`, `balanced`, `random`, `similarity`, `real`, `dissimilarity` |
| 100% | `margin`, `logistic` | `random`, `similarity`, `real` |
| 100% | `contrastive` | `individual`, `balanced`, `random`, `similarity`, `real` |
| 100% | `R` | `dissimilarity` |
| 100% | `R` if it is a ranking objective, otherwise `margin` | `random_dynamic` |
| 10, 25, 50% | `ce` | `individual`, `balanced`, `random`, `similarity`, `real` |
| 10, 25, 50% | `R` | `random`, `similarity`, `real`; also `individual` and `balanced` if `R` is `contrastive` |

Traditional models, at 10, 25, 50 and 100%: the five individual models, and both relational models with `random`, `similarity` and `real`.

Reasons for the candidates, from the pilot statistics on training data:

- `dissimilarity`: the mean partner similarity is below that of `random` by 1.4 to 1.8 standard deviations in the four corpora (limit: 0.5 in three). It adds the lower end of the range of partner similarity. It is restricted to two losses and full data because of its cost.
- `random_dynamic`: it separates a fixed random partner from a partner that changes in each epoch. One ranking objective is enough for this comparison.

mBERT, and BERTimbau of the size not chosen, stay out: they were candidates for one architecture per corpus, and comparisons between strategies do not need a second one. `faketruebr` is prepared but not used: its true articles are much longer than the fake ones, so length alone separates the classes.

### Selected settings

Written to `configs/official.yaml` by `tools/build_configs.py` from the files of `docs/selection/`. The same setting serves every strategy and fraction of a corpus. In that file and in the results, `selected` in the name of a configuration refers to these values.

| Corpus | Model | Learning rate | `margin` | `logistic` | `contrastive` |
|---|---|---|---|---|---|
| `puntuguese` | BERTimbau large | 3e-5 | w 0.5, m 2 | w 0.5 | w 1, temperature 0.1 |
| `fakebr` | BERTimbau base | 5e-5 | w 1, m 1 | w 1 | w 1, temperature 0.1 |
| `imdb_cad` | BERT base | 5e-5 | w 1, m 2 | w 1 | w 1, temperature 0.3 |
| `paradetox` | BERT base | 3e-5 | w 1, m 1 | w 1 | w 1, temperature 0.1 |

E5 selected `contrastive` as `R`, with a mean over corpora of 0.9242, against 0.9225 for `margin` and 0.9212 for `logistic`. This mean includes the `individual` control, as fixed for E2. `random_dynamic` therefore uses `margin`. The differences are small and only decide which objective is trained on reduced data; they are not a result.

The extension of E2 tested weight 0.25 on `puntuguese` for `margin` and `logistic`, and the choice stayed at 0.5.

## Counting

A **condition** is a combination of corpus, model, strategy, loss and fraction. A **fit** is one training. Deterministic models give the same fit for all seeds at 100% of the data unless pairs are random: it is trained once and listed under the first seed with the mark `deterministic`. Its result stands for every seed and no standard deviation is reported. Predictions of an `imdb_cad` model on `imdb_contrast` are an additional **evaluation**, not a fit.

The official matrix has 372 conditions (196 with Transformers and 176 with traditional models) and 1,748 fits: 980 on the GPU and 768 on the CPU. The 437 fits on `imdb_cad` are also evaluated on `imdb_contrast`.

## Statistical analysis

Added on 2026-12-30, after the freeze and at the request of the researcher. `docs/analysis-plan.md` defines the comparisons made with the stored predictions, and `docs/refinement.md` the supplementary campaigns. Nothing above this section changed. The next section describes the scope at the time of the freeze.

## Out of scope

Significance tests, other inferential statistics, causal interpretation and scientific conclusions are left to the researcher. Negative and inconsistent results are kept.
