# Pair-Aware Learning

Does training on pairs of texts from opposite classes change the performance of a classifier that reads one text at a time?

This repository contains the corpora preparation, the models, the experiment runner and the results of a study of that question in Portuguese and English. No answer is assumed: every comparison has control conditions, and unfavourable results are kept.

**Status:** the protocol is frozen and the official campaign follows. Its results will be added under `results/official/` when all runs are complete and verified. Earlier versions of the project are kept as the tags `v1.0.0`, `v2.0.0` and `v3.0.0`, and their results are not used here.

## Contents

1. [Design](#design)
2. [Repository structure](#repository-structure)
3. [Corpora](#corpora)
4. [Training strategies](#training-strategies)
5. [Models](#models)
6. [Objectives](#objectives)
7. [Controls and comparisons](#controls-and-comparisons)
8. [Phases and access to test data](#phases-and-access-to-test-data)
9. [Metrics](#metrics)
10. [Hardware and software](#hardware-and-software)
11. [Reproduction](#reproduction)
12. [Results layout](#results-layout)
13. [Limitations](#limitations)

## Design

Each corpus is a set of pairs with one positive and one negative text. A model always receives a single text, in training and in inference. Pairs only decide which texts share a batch and, for some objectives, which scores are compared. At test time no model knows that pairs exist.

The design separates four possible sources of a difference between conventional and pair-based training:

- the balance of classes inside the batch;
- the presence of a partner of the opposite class in the batch;
- the correspondence between partners, from random to original;
- an objective that uses the pair.

Within a corpus, all strategies share the architecture, the texts, the number of updates, the initial weights and the seeds.

## Repository structure

```text
configs/             corpora, exploratory campaigns and, after the freeze, the official one
containers/          container image
docs/selection/      validation results behind the choice of models and settings
src/pair_aware/
  data/              download, cleaning, grouping, partitions, audits
  pairing/           pair strategies, semantic similarity, nested subsets
  baselines/         TF-IDF models, conventional and relational
  losses/ models/ training/   Transformer classifier and its objectives
  evaluation/        metrics and thresholds
  experiments/       configuration, matrix, freeze, preflight and runner
  results/           integrity checks and summaries
tests/               automated tests
tools/               campaign manager, live progress and selection of settings
results/official/    official runs and summaries (after the official campaign)
```

`data/`, `artifacts/` and `.cache/` are created locally and are not versioned.

## Corpora

| Corpus | Language | Classes (positive / negative) | Relation between partners | Pairs: train / validation / test |
|---|---|---|---|---|
| `puntuguese` | Portuguese | pun / no pun | minimal edit that removes the pun | 1,981 / 284 / 570 |
| `fakebr` | Portuguese | fake / true news | articles on the same subject | 2,529 / 357 / 713 |
| `imdb_cad` | English | positive / negative review | minimal edit that flips the sentiment | 1,703 / 245 / 487 |
| `paradetox` | English | toxic / neutral | neutral paraphrase of a toxic sentence | 8,248 / 1,177 / 2,357 |
| `imdb_contrast` | English | positive / negative review | minimal edit that flips the sentiment | – / – / 488 |

`imdb_contrast` only evaluates models trained on `imdb_cad`. Its original reviews repeat the `imdb_cad` test set, so the edited members are also reported alone.

The relations are not equivalent, so results are reported per corpus and never pooled. Related pairs form groups that never cross partitions. `data/manifests/`, written by the preparation, records counts, exclusions and hashes. Corpora are downloaded from their authors and are not redistributed here. Some contain offensive content.

### Download

The texts are not stored in this repository. The links below open the exact version used here.

| Corpus | Download | Files used | Licence |
|---|---|---|---|
| `puntuguese` | [Superar/Puntuguese](https://huggingface.co/datasets/Superar/Puntuguese/tree/8166390b6d86535ad2d6fbe6f0fd59e9ebc82d14/pair_controlled) | `pair_controlled/` | CC-BY-SA-4.0 |
| `fakebr` | [roneysco/Fake.br-Corpus](https://github.com/roneysco/Fake.br-Corpus/tree/780f5516c4ae070761632d98ac3368f3ded09d35/size_normalized_texts) | `size_normalized_texts/` | none stated |
| `imdb_cad` | [acmi-lab/counterfactually-augmented-data](https://github.com/acmi-lab/counterfactually-augmented-data/tree/6f232a1d2a11462a30ce08fb4825b734ab30828e/sentiment/combined/paired) | `sentiment/combined/paired/` | Apache-2.0 |
| `imdb_contrast` | [allenai/contrast-sets](https://github.com/allenai/contrast-sets/tree/e2b87316ba7b30093bc9ffbc340e6550cab79f67/IMDb/data) | `IMDb/data/test_original.tsv`, `test_contrast.tsv` | none stated |
| `paradetox` | [s-nlp/paradetox](https://huggingface.co/datasets/s-nlp/paradetox/tree/958b799a4c3a7c16463632465aaaa8ad083235a8) | `train.tsv` | openrail++ (Hugging Face); CC0-1.0 ([GitHub](https://github.com/s-nlp/paradetox)) |

`faketruebr` is prepared by the code but not used in the experiments: [jpchav98/FakeTrue.Br](https://github.com/jpchav98/FakeTrue.Br/tree/37cdd5f2ac697a7cd3d678373f29a9d731a13e02) (`FakeTrueBr_corpus.csv`, no licence stated).

Manual download is not needed. This command downloads the files, checks their SHA-256 and recreates the partitions:

```bash
podman compose run --rm cpu python -m pair_aware.data.prepare --corpus all
podman compose run --rm cpu python -m pair_aware.data.audit --corpus all
```

## Training strategies

| Strategy | Partner of each text | Batch of 16 texts |
|---|---|---|
| `individual` | none | shuffled texts, class proportion varies |
| `balanced` | none | 8 positives and 8 negatives drawn independently |
| `random` | fixed random text of the opposite class | 8 pairs |
| `similarity` | one-to-one assignment with maximum total semantic similarity | 8 pairs |
| `real` | original partner in the corpus | 8 pairs |
| `random_dynamic` | random text, drawn again in each epoch | 8 pairs |
| `dissimilarity` | one-to-one assignment with minimum total semantic similarity | 8 pairs |

Every strategy uses each training text once per epoch. `random`, `similarity` and `dissimilarity` never join two texts of the same group, so they never recreate an original pair. Similarity is the cosine between embeddings of `intfloat/multilingual-e5-base`, computed on training texts only.

## Models

**Transformers.** One architecture per corpus, chosen on validation data among BERTimbau base, BERTimbau large and mBERT for Portuguese, and BERT base and mBERT for English:

| Corpus | Model | Learning rate | Maximum length |
|---|---|---|---|
| `puntuguese` | BERTimbau large | 3e-5 | 128 |
| `fakebr` | BERTimbau base | 5e-5 | 512 |
| `imdb_cad` | BERT base | 5e-5 | 512 |
| `paradetox` | BERT base | 3e-5 | 128 |

Training uses 5 epochs, batches of 16 texts, AdamW with weight decay 0.01, 10% warmup and BF16. The epoch with the best validation macro-F1 is evaluated.

**Traditional models.** All use word TF-IDF fitted on training texts.

| Model | Trained on | Role |
|---|---|---|
| `tfidf_linear_svm`, `tfidf_logreg` | texts | individual counterparts of the relational models |
| `pairwise_linear_svm`, `pairwise_logreg` | differences between partners | relational models; they score single texts |
| `tfidf_rbf_svm`, `tfidf_random_forest`, `tfidf_ensemble` | texts | conventional references of performance |

An individual linear model and its relational counterpart share solver, penalty and settings. SVMs and logistic regressions share one calibration procedure, based on out-of-fold scores. The tables behind every choice are in [docs/selection/](docs/selection/).

## Objectives

`L = CE + w * R`, where `s = logit_positive - logit_negative` is the score of one text.

| Name | R | Uses the identity of partners |
|---|---|---|
| `ce` | 0 | no |
| `margin` | `mean(max(0, m - (s_pos - s_neg)))` | yes |
| `logistic` | `mean(softplus(-(s_pos - s_neg)))` | yes |
| `contrastive` | supervised contrastive loss (SupCon) on the `[CLS]` states of the batch | no |

Parameters chosen on validation data, equal for every strategy of a corpus:

| Corpus | `margin` | `logistic` | `contrastive` |
|---|---|---|---|
| `puntuguese` | w 0.5, m 2 | w 0.5 | w 1, temperature 0.1 |
| `fakebr` | w 1, m 1 | w 1 | w 1, temperature 0.1 |
| `imdb_cad` | w 1, m 2 | w 1 | w 1, temperature 0.3 |
| `paradetox` | w 1, m 1 | w 1 | w 1, temperature 0.1 |

SupCon attracts texts of the same class and repels texts of opposite classes. It does not read which texts are partners: a pair strategy affects it only through the composition of the batch.

## Controls and comparisons

| Question | Compared conditions |
|---|---|
| Batch balance | `individual` and `balanced`, with `ce` |
| Partner in the batch | `balanced` and the pair strategies, with `ce` |
| Correspondence between partners | `random`, `similarity` and `real`, under the same loss |
| Objective that uses the pair | `ce` and `margin` or `logistic`, under the same strategy |
| SupCon with and without paired batches | `individual`, `balanced`, `random`, `similarity` and `real`, with `contrastive` |
| Pairs in linear models | individual and relational versions of the same model |
| Amount of training data | the above with 10, 25, 50 and 100% of the training texts |

Subsets are nested for a seed and made of whole groups. Validation and test never shrink.

### Official matrix

372 conditions and 1,748 trained models: 980 on the GPU and 768 on the CPU. `R` is the objective selected for reduced data, `contrastive`.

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

## Phases and access to test data

| Phase | Data | Seeds | Output |
|---|---|---|---|
| Development | synthetic data and pilot runs | 7 | `artifacts/` |
| Exploratory | training and validation | 7, 11, 19 | `artifacts/`, with the choices in `docs/selection/` |
| Official | training, validation and test | 13, 21, 42, 73, 101 | `results/official/` |

Test partitions are stored in a separate directory that exploratory campaigns do not mount. Rules of selection are committed before the results they govern are read.

An official campaign starts only if a preflight check confirms: branch `main` equal to `origin/main`, clean tree, committed lock and manifest, unchanged hashes of configuration, code, corpora and dependencies, and a passing test report for the same commit. All official models are trained from scratch.

## Metrics

- **Classification:** macro-F1 (main), accuracy, precision, recall, F1 per class, balanced accuracy and MCC, at the natural threshold. Results with a threshold fitted on validation are reported separately.
- **Ranking:** ROC-AUC and Pairwise Accuracy, the share of original pairs in which the positive text has the strictly higher score.
- **Pairs:** Pair Exact Match, the share of pairs with both texts classified correctly, and the margins between the scores and between the probabilities of partners.

Pair metrics always use the original pairs of the evaluated set, also for models trained on single texts. Score margins are in the scale of each model and are not comparable between families.

### Statistical comparisons

The summaries give means and standard deviations over seeds. Paired comparisons use the difference between conditions with the same seed. Their 95% intervals combine the variation between trainings and the variation between evaluation examples, resampled by `group_id`. The Holm correction is applied inside each question, over all corpora. Equivalence is claimed only if the 90% interval lies inside a margin fixed beforehand: 0.010 on `puntuguese`, 0.0056 on `imdb_cad` and 0.0018 on `paradetox`; it is not assessed on `fakebr`.

The comparisons were fixed on 2026-12-30, before the Transformer results on `imdb_cad`, `paradetox`, `imdb_contrast` and on reduced data existed. Those are confirmatory. The results of the traditional models and of the Transformers on the full `puntuguese` and part of `fakebr` had been seen, so their analysis is not.

## Hardware and software

Runs were made on a server with an Intel Core i9-14900KF and an NVIDIA RTX PRO 4500 Blackwell (32 GB), with rootless Podman 5.7. The image has Python 3.12, PyTorch 2.13 with CUDA 13.0, Transformers 5.15 and scikit-learn 1.9. Every package is pinned in `uv.lock`.

A GPU campaign is limited to 14 GiB of RAM and a CPU campaign to 10 GiB. The most demanding pilot run used 12.6 GiB of GPU memory.

## Reproduction

Requirements: Linux with systemd, rootless Podman and Python 3 on the host. Transformer runs also need an NVIDIA GPU exposed through CDI as `nvidia.com/gpu=0`.

### 1. Image, corpora and tests

```bash
podman compose build cpu
podman compose run --rm cpu python -m pair_aware.data.prepare --corpus all
podman compose run --rm cpu python -m pair_aware.data.audit --corpus all
podman compose run --rm cpu python -m pytest -q
```

### 2. Pretrained models

Campaigns run without network access, so the models must be in the local cache first:

```bash
podman compose run --rm cpu hf download intfloat/multilingual-e5-base --revision d128750597153bb5987e10b1c3493a34e5a4502a
podman compose run --rm cpu hf download neuralmind/bert-large-portuguese-cased --revision aa302f6ea73b759f7df9cad58bd272127b67ec28
podman compose run --rm cpu hf download neuralmind/bert-base-portuguese-cased --revision 94d69c95f98f7d5b2a8700c420230ae10def0baa
podman compose run --rm cpu hf download google-bert/bert-base-uncased --revision 86b5e0934494bd15c9632b12f734a8a67f723594
```

E1 also needs `google-bert/bert-base-multilingual-cased` at the revision given in `configs/e1_models.yaml`.

### 3. Exploratory campaigns

A campaign is one YAML file in `configs/`.

```bash
podman compose run --rm cpu python -m pair_aware.experiments.plan --config configs/pilot.yaml
python3 tools/campaign.py prepare --config configs/pilot.yaml
python3 tools/campaign.py start --config configs/pilot.yaml --mode exploratory --device gpu
python3 tools/campaign.py start --config configs/pilot.yaml --mode exploratory --device cpu
```

`prepare` encodes the training texts and builds the pair tables. It needs the GPU to be free. `start` detaches the campaign from the terminal, and GPU and CPU campaigns can run at the same time.

| Campaign | Purpose |
|---|---|
| `pilot` | checks of every model, strategy and loss, and cost measurements |
| `e1_models`, `e1_extension` | Transformer and learning rate |
| `e2_relation`, `e2_extension` | parameters of the relational objectives |
| `e3_controls` | descriptive run of the control strategies with the chosen settings |
| `e4_traditional`, `e4_extension` | settings of the traditional models |

`tools/choose_settings.py` applies the selection rules to complete campaigns, and `tools/build_configs.py` writes `configs/e3_controls.yaml` and `configs/official.yaml` from the selected settings.

### 4. Control and progress

```bash
python3 tools/campaign.py status
python3 tools/campaign.py pause pilot
python3 tools/campaign.py resume pilot
tools/watch.sh
```

`pause` stops after the current run and `stop` interrupts it. `resume` skips finished runs and is also the command to use after a reboot. `logs`, `failures` and `pending` give details. `tools/watch.sh` shows all campaigns live, with the current run and the estimated end. It only reads files and can be closed at any time.

`podman compose` mounts the whole repository, including test data. It is meant for preparation, audits and tests, not for exploratory campaigns.

### 5. Official campaign

`configs/official.yaml` is frozen by its lock and manifest. The commands run on a clean checkout of `main`, which must not change during the campaign.

```bash
python3 tools/campaign.py prepare --config configs/official.yaml
podman compose run --rm cpu python -m pair_aware.experiments.testreport
python3 tools/campaign.py start --config configs/official.yaml --mode official --device gpu
python3 tools/campaign.py start --config configs/official.yaml --mode official --device cpu
```

### 6. Verification and summaries

```bash
podman compose run --rm cpu python -m pair_aware.results.verify --root results/official/runs --manifest configs/official.manifest.json --skip-thresholds
podman compose run --rm cpu python -m pair_aware.results.summarize
```

`verify` recomputes the metrics from the stored predictions and compares the runs with the manifest. `--skip-thresholds` is for copies without the validation predictions, which are not versioned; omit it where the campaign was run.

## Results layout

`results/official/runs/<corpus>/<language>/<model>/<strategy>/<loss>/<configuration>/seed_<n>/` contains:

| File | Content |
|---|---|
| `config.json` | resolved settings, hashes and commit |
| `metrics.json` | all metrics, at the natural and the fitted threshold |
| `predictions.csv` | example id, pair id, label, score and probability |
| `history.csv` | training history by epoch, for Transformers |
| `runtime.json` | time, memory, tokens and updates |
| `completed.json` | checksums of the files above |

Lists of example ids and pair tables are stored once in a shared registry and referenced by hash. Results never contain texts. Summaries are written to `results/official/summary/`.

A deterministic model gives the same fit for every seed. It is trained once, marked `deterministic`, and has no standard deviation.

## Limitations

- Each corpus has its own kind of relation and may have its own architecture, so differences between corpora cannot be attributed to language or relation alone.
- Validation macro-F1 on `fakebr` is above 0.99 for conventional training, which leaves little room for differences between strategies. Its classes also differ in surface features such as final punctuation.
- 5 to 15% of the `fakebr` texts exceed 512 tokens and are truncated.
- In `paradetox`, more than half of the neutral texts and none of the toxic ones contain capital letters. Its texts are lowercased for every model.
- The author partitions of `puntuguese` share some question openings with different answers.
- The search for settings is small, and settings chosen on the full training set are reused for the reduced subsets.
- Fine-tuning can collapse to a single predicted class. Such runs are kept, and the summaries count them in `single_class_runs`.
- Smaller subsets also receive fewer updates, so the effect of the amount of data is not isolated from the length of training.
