# Pair-Aware Learning

Does training on pairs of texts from opposite classes change the performance of a classifier that reads one text at a time?

This repository contains the corpora preparation, the models, the experiment runner and the results of a study of that question in Portuguese and English. No answer is assumed: every comparison has control conditions, and unfavourable results are kept.

**In short:** Transformers and TF-IDF models are trained on four corpora whose texts come in pairs of opposite classes, such as a pun and its edited version without the pun. The same texts are presented alone, in balanced batches, or with random, similar or original partners, under four loss functions and with 10 to 100% of the data. All models are then evaluated on single texts, with five seeds and paired statistical comparisons.

**Status:** the official campaign is complete. Its 1,748 trained models and 2,185 evaluations were verified and are in `results/official/`, with a summary in [Official results](#official-results). The four supplementary campaigns, with 824 more models, are also complete and verified, in `results/supplementary/`; see [Supplementary results](#supplementary-results). The [third stage](#third-stage-pair-properties), with 856 more models, studies properties of the pairs; it is complete and verified, with its own [results](#results-of-the-third-stage). Earlier versions of the project are kept as the tags `v1.0.0`, `v2.0.0` and `v3.0.0`, and their results are not used here.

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
13. [Official results](#official-results)
14. [Supplementary results](#supplementary-results)
15. [Third stage: pair properties](#third-stage-pair-properties)
16. [Tables and figures](#tables-and-figures)
17. [Limitations](#limitations)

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
configs/             corpora and campaigns: exploratory, official and supplementary
containers/          container image and the pinned packages for the figures
docs/selection/      validation results behind the choice of models and settings
src/pair_aware/
  data/              download, cleaning, grouping, partitions, audits
  pairing/           pair strategies, semantic similarity, nested subsets
  baselines/         TF-IDF models, conventional and relational
  losses/ models/ training/   Transformer classifier and its objectives
  evaluation/        metrics and thresholds
  experiments/       configuration, matrix, freeze, preflight and runner
  results/           integrity checks and summaries
  analysis/          paired comparisons, pairs, errors, surface-only controls, tables and figures
tests/               automated tests
tools/               campaign manager, live progress and selection of settings
results/             official and supplementary runs, summaries, analyses, tables and figures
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

Three corpora were added for the [third stage](#third-stage-pair-properties):

| Corpus | Language | Classes (positive / negative) | Relation between partners | Pairs: train / validation / test |
|---|---|---|---|---|
| `multiblimp_pt` | Portuguese | grammatical / ungrammatical sentence | one word changed by rule, which breaks agreement | 1,403 / 176 / 335 |
| `porsimplessent` | Portuguese | original / simplified sentence | simplification by a linguist, without splitting the sentence | 1,092 / 156 / 264 |
| `museum_pt` | Portuguese | original / simplified sentence | simplification of museum texts by linguists | – / – / 328 |

`museum_pt` only evaluates models trained on `porsimplessent`. All sentences of one article form one group in `porsimplessent`.

`multiblimp_pt` keeps one pair per source sentence, and sentences of the same source document stay in one partition. The document comes from the sentence identifiers of the treebanks. For CINTIL, whose identifiers are only numbers, sentences at most 20 positions apart are treated as one document. 351 of the 1,914 sentences, from GSD and DANTEStocks, have no information on their document, so neighbours among them cannot be excluded. It covers only subject agreement: verb number (93 test pairs), person (132) and gender (13), and participle number (66) and gender (31). In 144 test pairs the wrong form is also a wrong form in the training data. Results on it describe these controlled phenomena, not grammatical acceptability in general.

The labels of `porsimplessent` and `museum_pt` say that a sentence is an original or its simplification. They are not an absolute scale of complexity: a simplified sentence may be harder than another original. The two sets also differ in genre, news against museum texts, and in the criteria of simplification.

`fakebr` pairs articles on the same subject, which are less similar than the partners chosen by similarity (mean cosine 0.874 against 0.895); in the other corpora of the first stages the original partner is the closest. It is therefore read as a control for thematic pairs, not as another case of edited pairs.

Two further sets, approved on 2026-12-30 before any confirmatory result was read, are used only in the supplementary campaign with new seeds. They never take part in the choice of models or settings:

| Set | Evaluates models trained on | Classes | Texts |
|---|---|---|---:|
| `amazon_polarity` | `imdb_cad` | positive / negative product review | 2,000 per class |
| `civil_comments` | `paradetox` | toxicity of at least 0.5 / exactly 0, comments of 5 to 25 words | 2,000 per class |

The third stage adds four sets for models trained on `imdb_cad`, used by the authors of PairCFR: `amazon_reviews`, `yelp_reviews` and `twitter_sentiment`, with 3,000 texts per class, and `movie_sentences` (SST-2), with 900.

Texts are drawn once with a fixed seed from the public test files, and those that share content with the training or validation texts are left out. They have no pairs, so only classification metrics and ROC-AUC apply. Classes are balanced by design and do not describe natural frequencies.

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
| `multiblimp_pt` | [jumelet/multiblimp](https://huggingface.co/datasets/jumelet/multiblimp/tree/de923efa8d2483d6b13364ee68e65308e990a991/por) | `por/data.tsv` | CC-BY-4.0; the source treebanks have their own licences |
| `porsimplessent` | [sidleal/porsimplessent](https://github.com/sidleal/porsimplessent/tree/c0b7bb6ccda6b40ebd7f5524b08a5699b2266ffe/pss) | `pss3_align_no_splits_ori_nat.tsv` | CC-BY-4.0 |
| `museum_pt` | [scalercio/eval-llms-simplification-pt](https://github.com/scalercio/eval-llms-simplification-pt/tree/93ec9fd8adc280b74457e2f18528e70ebc41ff75/data/museu) | `test.complex`, `test.simple` | Apache-2.0 |
| `amazon_polarity` | [fancyzhx/amazon_polarity](https://huggingface.co/datasets/fancyzhx/amazon_polarity/tree/9d9c45c18f8c3cf1b23a3c27917b60cbf28f3289/amazon_polarity) | `test-00000-of-00001.parquet` | Apache-2.0 |
| `civil_comments` | [google/civil_comments](https://huggingface.co/datasets/google/civil_comments/tree/f2970eb3a55777454c94069077cc8d9b5866312d/data) | `test-00000-of-00001.parquet` | CC0-1.0 |
| `amazon_reviews` | [Siki-77/amazon6_5core_polarity](https://huggingface.co/datasets/Siki-77/amazon6_5core_polarity/tree/6aa92253d2f7c7519d628a55544cec59231c1302) | `test.csv` | Apache-2.0 |
| `yelp_reviews` | [fancyzhx/yelp_polarity](https://huggingface.co/datasets/fancyzhx/yelp_polarity/tree/bbf1c97a1f0cf005e5aded43839fd814654a1557/plain_text) | `test-00000-of-00001.parquet` | none stated |
| `twitter_sentiment` | [Siki-77/twitter2017](https://huggingface.co/datasets/Siki-77/twitter2017/tree/eb407d5702e518776bd3cad5959c610b139e16dc) | `test.csv` | Apache-2.0 |
| `movie_sentences` | [Siki-77/sst2](https://huggingface.co/datasets/Siki-77/sst2/tree/21ae0249decd4efa4a36e47b29b56817183ad284) | `test.csv` | Apache-2.0 |

`faketruebr` is prepared by the code but not used in the experiments: [jpchav98/FakeTrue.Br](https://github.com/jpchav98/FakeTrue.Br/tree/37cdd5f2ac697a7cd3d678373f29a9d731a13e02) (`FakeTrueBr_corpus.csv`, no licence stated).

References of the corpora:

| Corpus | Reference |
|---|---|
| `puntuguese` | Inácio et al. [Puntuguese: A Corpus of Puns in Portuguese with Micro-edits](https://aclanthology.org/2024.lrec-main.1167). LREC-COLING 2024 |
| `fakebr` | Monteiro et al. [Contributions to the Study of Fake News in Portuguese: New Corpus and Automatic Detection Results](https://doi.org/10.1007/978-3-319-99722-3_33). PROPOR 2018 |
| `imdb_cad` | Kaushik, Hovy and Lipton. [Learning the Difference that Makes a Difference with Counterfactually-Augmented Data](https://arxiv.org/abs/1909.12434). ICLR 2020 |
| `imdb_contrast` | Gardner et al. [Evaluating Models' Local Decision Boundaries via Contrast Sets](https://aclanthology.org/2020.findings-emnlp.117). Findings of EMNLP 2020 |
| `paradetox` | Logacheva et al. [ParaDetox: Detoxification with Parallel Data](https://aclanthology.org/2022.acl-long.469). ACL 2022 |
| `multiblimp_pt` | Jumelet, Weissweiler, Nivre and Bisazza. [MultiBLiMP 1.0: A Massively Multilingual Benchmark of Linguistic Minimal Pairs](https://aclanthology.org/2026.tacl-1.10). TACL 14, 2026 |
| `porsimplessent` | Leal, Duran and Aluísio. [A Nontrivial Sentence Corpus for the Task of Sentence Readability Assessment in Portuguese](https://aclanthology.org/C18-1034/). COLING 2018 |
| `museum_pt` | Scalercio, Finatto and Paes. [Enhancing Sentence Simplification in Portuguese: Leveraging Paraphrases, Context, and Linguistic Features](https://aclanthology.org/2024.findings-acl.895). Findings of ACL 2024. They curated simplifications by linguists proposed earlier by Finatto and Tcacenco |
| `amazon_polarity`, `yelp_reviews` | Zhang, Zhao and LeCun. [Character-level Convolutional Networks for Text Classification](https://arxiv.org/abs/1509.01626). NIPS 2015 |
| `civil_comments` | Borkan et al. [Nuanced Metrics for Measuring Unintended Bias with Real Data for Text Classification](https://arxiv.org/abs/1903.04561). WWW 2019 Companion |
| `amazon_reviews` | Ni, Li and McAuley. [Justifying Recommendations using Distantly-Labeled Reviews and Fine-Grained Aspects](https://aclanthology.org/D19-1018/). EMNLP 2019; copy by the authors of PairCFR |
| `twitter_sentiment` | Rosenthal, Farra and Nakov. [SemEval-2017 Task 4: Sentiment Analysis in Twitter](https://aclanthology.org/S17-2088/). SemEval 2017; same copy |
| `movie_sentences` | Socher et al. [Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank](https://aclanthology.org/D13-1170/). EMNLP 2013; same copy |

Manual download is not needed. `pair_aware.data.prepare` downloads the files, checks their SHA-256 and recreates the partitions; see [Reproduction](#reproduction).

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
| `matched` | one-to-one assignment to texts of other groups that are about as close as the original partner | 8 pairs |

Every strategy uses each training text once per epoch. `random`, `similarity` and `dissimilarity` never join two texts of the same group, so they never recreate an original pair. The same holds for `matched`. Similarity is the cosine between embeddings of `intfloat/multilingual-e5-base`, computed on training texts only.

`matched` exists to separate the correspondence of the original pair from its proximity. For each text it looks for a partner whose cosine, word overlap (Jaccard) and relative length difference are the closest to those of the original pair, with weights 4, 2 and 1 on differences in standard deviations. It is only possible where such partners exist. The share of training pairs with another partner at a comparable distance (cosine within 0.01, overlap and length difference within 0.1) is 88.1% on `fakebr`, 5.2% on `puntuguese`, 4.2% on `paradetox`, 0.7% on `porsimplessent` and 0.1% on `imdb_cad`. In `multiblimp_pt` the partners differ in one word, so none exists. The strategy is therefore used on `fakebr` alone.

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
| Supplementary | training, validation and test | the official ones; 103, 107, 109, 113, 127 in S3; the third stage has [its own](#third-stage-pair-properties) | `results/supplementary/` |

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

### Machine used

| Component | Value |
|---|---|
| CPU | Intel Core i9-14900KF, 32 threads |
| RAM | 61 GiB, of which the account may use 32 GiB |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |
| System | Ubuntu 26.04.1 LTS, Linux 7.0 |
| NVIDIA driver / Container Toolkit | 595.112.07 / 1.20.1 |
| Containers | rootless Podman 5.7.0, podman-compose 1.5.0 |

A GPU campaign is limited to 14 GiB of RAM and a CPU campaign to 10 GiB. Each uses at most 7 CPU threads.

### Library versions

The container image has everything below. All packages, including indirect dependencies, are pinned with hashes in `uv.lock`, and the base image is pinned by digest in `containers/Containerfile`.

| Library | Version | Library | Version |
|---|---|---|---|
| Python | 3.12.12 | tokenizers | 0.22.2 |
| PyTorch | 2.13.0 (CUDA 13.0) | sentencepiece | 0.2.3 |
| Transformers | 5.15.0 | safetensors | 0.8.0 |
| scikit-learn | 1.9.0 | huggingface-hub | 1.33.0 |
| NumPy | 2.5.3 | NLTK | 3.10.4 |
| SciPy | 1.17.0 | PyYAML | 6.0.5 |
| pandas | 2.3.2 | tqdm | 4.70.2 |

Development tools: pytest 9.2.0, ruff 0.17.8, mypy 2.5.0. Every run also records its own versions in `runtime.json`.

The figures use Matplotlib 3.11.2, which is not in the image. It is pinned with hashes in `containers/figures.txt` and installed in `.cache/figures` ([step 10](#10-tables-and-figures)), so the image that ran the experiments does not change.

### Pretrained models

| Model | Revision | Use |
|---|---|---|
| [neuralmind/bert-large-portuguese-cased](https://huggingface.co/neuralmind/bert-large-portuguese-cased) | `aa302f6e` | `puntuguese` |
| [neuralmind/bert-base-portuguese-cased](https://huggingface.co/neuralmind/bert-base-portuguese-cased) | `94d69c95` | `fakebr` |
| [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) | `86b5e093` | `imdb_cad`, `paradetox` |
| [google-bert/bert-base-multilingual-cased](https://huggingface.co/google-bert/bert-base-multilingual-cased) | `3f076fdb` | candidate in the selection of models |
| [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) | `d1287505` | similarity between texts, for pairing only |

### Cost of training

Measured on the machine above, in the selection runs with the full training set or close to it. Time is the mean of one run, with training, validation and prediction. Memory is the highest value observed.

| Corpus | Model | Time per run | GPU memory | RAM |
|---|---|---:|---:|---:|
| `puntuguese` | BERTimbau large | 85 s | 6.3 GiB | 6.7 GiB |
| `fakebr` | BERTimbau base | 150 s | 4.7 GiB | 4.1 GiB |
| `imdb_cad` | BERT base | 81 s | 4.6 GiB | 4.5 GiB |
| `paradetox` | BERT base | 131 s | 2.1 GiB | 4.5 GiB |

The most demanding candidate, BERTimbau large on `fakebr`, used 12.6 GiB of GPU memory. The 980 official GPU runs took 18.9 hours, one at a time, and the 768 official CPU runs took 49 minutes. The 760 GPU runs of the third stage took 15.4 hours. GPU memory counts the tensors of PyTorch; the CUDA context and its cache need more, so 12 GB is a cautious minimum for the official campaign and 16 GB for the whole search.

### Requirements for another machine

| | Traditional models, tests and analyses | Transformers |
|---|---|---|
| System | Linux x86-64, or Windows with WSL 2 | same |
| CPU | 8 threads | 8 threads |
| Free RAM | 10 GiB | 14 GiB |
| GPU | none | NVIDIA with BF16 support and a driver for CUDA 13.0 (on Linux, 580.65 or later) |
| Free disk | 25 GB | 40 GB |

The code uses Linux file locks and `/proc`, so it does not run directly on Windows; WSL 2 is required there. macOS, AMD GPUs and Docker were not tested.

## Reproduction

All commands run in a Linux terminal, from the root of the repository. On Windows, that terminal is the one of WSL 2.

### 1. Prepare the machine

#### Linux

Ubuntu 24.04 or later:

```bash
sudo apt update
sudo apt install -y git python3 podman podman-compose
loginctl enable-linger "$USER"
```

`enable-linger` keeps campaigns running after the session ends. On a shared server, ask the administrator about packages and policies.

For the GPU, install the NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), then describe the GPU to Podman. Repeat the first command after a driver update.

```bash
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
nvidia-ctk cdi list
```

The list must have `nvidia.com/gpu=0`. For another GPU, give its name before the commands: `export PAIR_AWARE_GPU=nvidia.com/gpu=1`.

#### Windows

1. In PowerShell as administrator, install WSL 2 with Ubuntu, and restart if asked:

   ```powershell
   wsl --install -d Ubuntu-24.04
   wsl --update
   ```

2. For the GPU, install the [NVIDIA driver for Windows](https://www.nvidia.com/Download/index.aspx). Do not install a Linux display driver inside WSL; [the Windows driver is the only one needed](https://docs.nvidia.com/cuda/wsl-user-guide).

3. Give WSL enough memory. Create `%UserProfile%\.wslconfig` with the lines below, then run `wsl --shutdown`:

   ```ini
   [wsl2]
   memory=20GB
   ```

4. Open Ubuntu. Campaigns need systemd, which is [the default in current Ubuntu versions](https://learn.microsoft.com/windows/wsl/systemd). If `systemctl --user status` fails, add the lines below to `/etc/wsl.conf` and run `wsl --shutdown` in PowerShell:

   ```ini
   [boot]
   systemd=true
   ```

5. Inside Ubuntu, follow the Linux steps above, except the driver. WSL offers all GPUs as one device, so also run:

   ```bash
   echo 'export PAIR_AWARE_GPU=nvidia.com/gpu=all' >> ~/.bashrc
   source ~/.bashrc
   ```

Clone the repository inside the Linux file system, for example in `~/`, and not in `/mnt/c`: access is faster and line endings are kept. A campaign stops if Windows sleeps or WSL is shut down; `resume` continues it.

The Windows steps follow the documentation of Microsoft and NVIDIA. The experiments were run only on the Linux machine described above.

### 2. Code, image and corpora

```bash
git clone https://github.com/avelando/pair-aware.git
cd pair-aware
podman compose build cpu
podman compose run --rm cpu python -m pair_aware.data.prepare --corpus all
podman compose run --rm cpu python -m pair_aware.data.audit --corpus all
podman compose run --rm cpu python -m pytest -q
```

To check that containers see the GPU:

```bash
podman compose run --rm gpu python -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.is_bf16_supported())"
```

### 3. Pretrained models

Campaigns run without network access, so the models must be in the local cache first, about 8 GB:

```bash
podman compose run --rm cpu hf download intfloat/multilingual-e5-base --revision d128750597153bb5987e10b1c3493a34e5a4502a
podman compose run --rm cpu hf download neuralmind/bert-large-portuguese-cased --revision aa302f6ea73b759f7df9cad58bd272127b67ec28
podman compose run --rm cpu hf download neuralmind/bert-base-portuguese-cased --revision 94d69c95f98f7d5b2a8700c420230ae10def0baa
podman compose run --rm cpu hf download google-bert/bert-base-uncased --revision 86b5e0934494bd15c9632b12f734a8a67f723594
podman compose run --rm cpu hf download google-bert/bert-base-multilingual-cased --revision 3f076fdb1ab68d5b2880cb87a0886f315b8146f8
```

### 4. A single run

Good for a first test. These runs use validation data and write to `artifacts/exploratory/pilot/`.

```bash
podman compose run --rm cpu python -m pair_aware.experiments.plan --config configs/pilot.yaml
podman compose run --rm cpu python -m pair_aware.experiments.run --config configs/pilot.yaml --mode exploratory --allow-visible-evaluation --device cpu --corpus puntuguese --model tfidf_logreg
podman compose run --rm gpu python -m pair_aware.experiments.prepare_pairs --config configs/pilot.yaml
podman compose run --rm gpu python -m pair_aware.experiments.run --config configs/pilot.yaml --mode exploratory --allow-visible-evaluation --device gpu --corpus puntuguese --model bertimbau-base --strategy random --loss ce
```

`--corpus`, `--model`, `--strategy`, `--loss`, `--seed` and `--limit` choose which runs of the file are executed. `prepare_pairs` is needed once per configuration, before any strategy that forms pairs. `--allow-visible-evaluation` is needed because `podman compose` mounts the whole repository; the exploratory mode does not read the test partition.

### 5. Exploratory campaigns

A campaign is one YAML file in `configs/`. The campaign manager runs it in the background and hides the test data.

```bash
python3 tools/campaign.py prepare --config configs/pilot.yaml
python3 tools/campaign.py start --config configs/pilot.yaml --mode exploratory --device gpu
python3 tools/campaign.py start --config configs/pilot.yaml --mode exploratory --device cpu
```

`prepare` encodes the training texts and builds the pair tables. It needs the GPU to be free. GPU and CPU campaigns can run at the same time.

| Campaign | Purpose |
|---|---|
| `pilot` | checks of every model, strategy and loss, and cost measurements |
| `e1_models`, `e1_extension` | Transformer and learning rate |
| `e2_relation`, `e2_extension` | parameters of the relational objectives |
| `e3_controls` | descriptive run of the control strategies with the chosen settings |
| `e4_traditional`, `e4_extension` | settings of the traditional models |

`tools/choose_settings.py` applies the selection rules to complete campaigns, and `tools/build_configs.py` writes the E3, official and supplementary campaigns from the selected settings.

### 6. Control and progress

```bash
python3 tools/campaign.py status
python3 tools/campaign.py pause pilot
python3 tools/campaign.py resume pilot
tools/watch.sh
```

`pause` stops after the current run and `stop` interrupts it. `resume` skips finished runs and is also the command to use after a reboot. `logs`, `failures` and `pending` give details. Each campaign starts as a service of your own systemd session, so it keeps running when the terminal or the SSH connection closes. `tools/watch.sh` shows all campaigns live, with the current run and the estimated end. It only reads files and can be closed at any time.

### 7. Official campaign

The official results come from commit `233ce4c`. `configs/official.yaml` is frozen by a lock and a manifest with the hashes of code, corpora, dependencies and pair tables. The campaign runs only on a clean `main` equal to `origin/main`, and the checkout must not change while it runs.

To repeat it, use your own copy of the repository. Embeddings computed on another GPU may differ in the last decimal places, and the lock would refuse them, so the campaign must be frozen again there. The settings stay the same:

```bash
git checkout main
git remote set-url origin <address of your copy>
git rm -r -q --ignore-unmatch results/official
git commit -q --allow-empty -m "repeat the official campaign"
python3 tools/campaign.py prepare --config configs/official.yaml
podman compose run --rm cpu python -m pair_aware.experiments.freeze --config configs/official.yaml
git add configs/official.lock.json configs/official.manifest.json
git commit -q --allow-empty -m "freeze the campaign on this machine"
git push -u origin main
podman compose run --rm cpu python -m pair_aware.experiments.testreport
python3 tools/campaign.py start --config configs/official.yaml --mode official --device gpu
python3 tools/campaign.py start --config configs/official.yaml --mode official --device cpu
```

Training is deterministic for a given seed, code, library versions and hardware. On another GPU or driver, small numerical differences are expected, and individual runs may differ from the published ones. Comparisons should be made on means and intervals, not on single runs.

### 8. Supplementary campaigns

They answer questions that the official matrix leaves open, use the same settings and write to `results/supplementary/<campaign>/`. None replaces an official result.

| Campaign | Question | GPU runs |
|---|---|---:|
| `s1_scarce_ranking` | Do objectives that read the partner help with 10, 25 and 50% of the data? | 240 |
| `s2_fakebr_neutralized` | Does `fakebr` stay near the ceiling without capitals and final, repeated or quotation marks, and without any punctuation? | 50 |
| `s3_more_seeds` | Are the main comparisons stable with five more seeds, and do they hold on texts from other sources? | 320 |
| `s4_equal_updates` | How much of the effect of less data comes from fewer updates? | 160 |

They follow the steps of the official campaign with `--mode supplementary` and the files of `configs/supplementary/`. S2 first needs its two variants of the corpus:

```bash
podman compose run --rm cpu python -m pair_aware.data.variant fakebr_neutralized
podman compose run --rm cpu python -m pair_aware.data.variant fakebr_unpunctuated
```

S3 first needs its two external sets (132 MB to download). Their files are in Parquet, so this step alone uses `pyarrow` 27.0.0, installed in a local folder and not in the image:

```bash
podman compose run --rm cpu uv pip install --no-deps --target .cache/pyarrow pyarrow==27.0.0
podman compose run --rm -e PYTHONPATH=/workspace/src:/workspace/.cache/pyarrow cpu python -m pair_aware.data.external all
```

The four campaigns of the [third stage](#third-stage-pair-properties) follow the same steps, with the files `p1_portuguese_pairs`, `p2_pair_closeness`, `p2_matched_partner` and `p3_paircfr`. P1 is written by `tools/build_configs.py` from `docs/selection/p1_*.json`; the searches behind it are listed in [docs/selection/](docs/selection/). P2 needs six variants of the corpora, and P3 the four new external sets:

```bash
for corpus in puntuguese imdb_cad paradetox; do
  for half in closest farthest; do
    podman compose run --rm cpu python -m pair_aware.data.variant ${corpus}_${half}
  done
done
podman compose run --rm -e PYTHONPATH=/workspace/src:/workspace/.cache/pyarrow cpu python -m pair_aware.data.external all
```

`configs/p0_checks.yaml` is a technical check: it repeats two official runs, whose training history must be identical, and tries the settings of P3 on validation data.

### 9. Verification, summaries and analyses

```bash
podman compose run --rm cpu python -m pair_aware.results.verify --root results/official/runs --manifest configs/official.manifest.json --skip-thresholds
podman compose run --rm cpu python -m pair_aware.results.summarize
podman compose run --rm cpu python -m pair_aware.analysis.compare
podman compose run --rm gpu python -m pair_aware.analysis.describe_pairs
podman compose run --rm cpu python -m pair_aware.analysis.describe_errors
podman compose run --rm cpu python -m pair_aware.analysis.surface_controls evaluate
```

`verify` recomputes the metrics from the stored predictions and compares the runs with the manifest. `--skip-thresholds` is for copies without the validation predictions, which are not versioned; omit it where the campaign was run.

| Command | Output in `results/official/analysis/` |
|---|---|
| `compare` | paired differences, intervals, corrections, equivalence and learning curves |
| `describe_pairs` | similarity, overlap and edits of each pair, in numbers and ids only |
| `describe_errors` | performance by band of similarity, agreement between conditions, change from `imdb_cad` to `imdb_contrast` |
| `surface_controls` | models that read only length, punctuation, capitals and characters |

The supplementary campaigns have their own comparisons, written to `results/supplementary/analysis/<campaign>/`. They also read the official runs and are labelled `supplementary`:

```bash
podman compose run --rm cpu python -m pair_aware.results.verify --root results/supplementary/s1_scarce_ranking/runs --manifest configs/supplementary/s1_scarce_ranking.manifest.json --skip-thresholds
podman compose run --rm cpu python -m pair_aware.analysis.supplementary --campaign s1_scarce_ranking
```

S4 also reads S1. Without `--campaign`, all four are analysed. For S3, `primary.csv` repeats the main comparisons with all ten seeds and with the five new seeds alone.

The third stage has its own comparisons, and `describe_behaviour` reads the official and S3 runs without any new training:

```bash
podman compose run --rm cpu python -m pair_aware.analysis.third_stage
podman compose run --rm cpu python -m pair_aware.analysis.strata
podman compose run --rm gpu python -m pair_aware.analysis.describe_halves
podman compose run --rm cpu python -m pair_aware.analysis.linear_review
podman compose run --rm cpu python -m pair_aware.analysis.describe_behaviour
```

`third_stage` makes the planned and secondary comparisons. `strata` repeats them by length cue, and by phenomenon on `multiblimp_pt`. `describe_halves` compares the two halves of P2, and `linear_review` reviews the official relational linear models.

The corpora of P1 get the same descriptions, in `results/supplementary/analysis/portuguese/`:

```bash
podman compose run --rm gpu python -m pair_aware.analysis.describe_pairs --dataset multiblimp_pt --dataset porsimplessent --dataset museum_pt --traditional docs/selection/p1_traditional.json --output results/supplementary/analysis/portuguese
podman compose run --rm cpu python -m pair_aware.analysis.describe_behaviour --study p1_portuguese_pairs
podman compose run --rm cpu python -m pair_aware.analysis.surface_controls evaluate --corpus multiblimp_pt --corpus porsimplessent --output results/supplementary/analysis/portuguese
```

### 10. Tables and figures

Both are made from the analyses in `results/`, without the corpora or a GPU:

```bash
podman compose run --rm cpu python -m pair_aware.analysis.report
podman compose run --rm cpu uv pip install --no-deps --require-hashes --target .cache/figures -r containers/figures.txt
podman compose run --rm -e PYTHONPATH=src:.cache/figures cpu python -m pair_aware.analysis.figures
```

The first command writes the CSV tables and the data of each figure. The second needs the network and runs only once. The third reads only `results/report/figures/data/` and writes each figure as PDF and PNG.

### Common problems

| Message or symptom | What to do |
|---|---|
| `Need 14 GiB of available account memory` | close other programs, or raise `memory` in `.wslconfig` |
| `GPU has existing compute processes` | wait for them to end; two trainings on one GPU are refused |
| `unresolvable CDI devices` | generate the CDI file again and check the name in `PAIR_AWARE_GPU` |
| `No valid prepared pair table` | run `prepare` for that configuration |
| `Frozen ... differs from the current value` | the machine or the code changed after the freeze; freeze again in your own copy |
| `rootless netns: kill network process: permission denied` after a `podman compose run` | harmless: the command has finished and its container was removed |
| `Exploratory mode requires data/evaluation to be absent` | use the campaign manager, or `--allow-visible-evaluation` in a single run |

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

## Official results

Mean macro-F1 of the Transformers on the test sets, with all training data and five seeds. "Paired" is the mean of `random`, `similarity` and `real`:

| Condition | `puntuguese` | `fakebr` | `imdb_cad` | `paradetox` |
|---|---:|---:|---:|---:|
| `individual`, `ce` | 0.7505 | 0.9945 | 0.9409 | 0.9786 |
| `balanced`, `ce` | 0.7488 | 0.9961 | 0.9415 | 0.9785 |
| paired, `ce` | 0.7552 | 0.9962 | 0.9415 | 0.9776 |
| paired, `margin` | 0.7464 | 0.9959 | 0.9407 | 0.9777 |
| paired, `logistic` | 0.7495 | 0.9950 | 0.9424 | 0.9776 |
| paired, `contrastive` | 0.7362 | 0.9962 | 0.9405 | 0.9781 |

Outcome of the 40 planned tests, after the correction inside each question:

| Outcome | Tests |
|---|---:|
| Difference | 0 |
| Equivalence within the margin fixed beforehand | 7 |
| Inconclusive | 33, of which 10 on `fakebr`, where equivalence is not assessed |

The seven equivalences are: a partner in the batch against a balanced batch on `imdb_cad`; original against random and against similar partners on `imdb_cad` and `paradetox`; and `margin` and `logistic` against `ce` on `paradetox`. An inconclusive test does not show that two conditions are equal. All values are in `results/official/analysis/primary.csv`.

**Relational linear models lose performance.** Against the conventional version of the same model, training on differences between original partners is worse on `fakebr` and `paradetox` with both models, and on `imdb_cad` with the linear SVM in macro-F1 and with both in ROC-AUC. It is never better on these four. The only interval in favour of a relational model is on `imdb_contrast`, for the SVM with similar partners: 1.95 points (0.53 to 3.37, not corrected). Differences in percentage points, all training data; bold where p < 0.05 after the Holm correction over corpora, models and partners:

| Corpus | Model | `real` − conventional, macro-F1 | ROC-AUC | Brier score | `real` − `random`, macro-F1 |
|---|---|---:|---:|---:|---:|
| `puntuguese` | linear SVM | 0.54 | −0.01 | 0.01 | 0.09 |
| `puntuguese` | logistic regression | −0.08 | 0.07 | −0.00 | −0.02 |
| `fakebr` | linear SVM | **−3.30** | **−1.92** | **2.13** | **−2.19** |
| `fakebr` | logistic regression | **−3.58** | **−2.26** | **2.43** | **−2.20** |
| `imdb_cad` | linear SVM | **−2.77** | **−1.12** | **1.07** | **−2.17** |
| `imdb_cad` | logistic regression | −0.20 | **−0.39** | 0.27 | 0.18 |
| `paradetox` | linear SVM | **−2.18** | **−1.33** | **1.87** | **−0.98** |
| `paradetox` | logistic regression | **−2.00** | **−1.26** | **1.70** | **−1.06** |

A higher Brier score is worse. On `fakebr` and `paradetox`, random and similar partners also lose, but less than the original ones. The loss also appears in ROC-AUC, so it does not come from the threshold alone. This analysis is retrospective, made after the results were seen, and compares complete methods: the relational and the conventional model differ in training examples and in their number, not only in the use of pairs. It says nothing about the Transformer objectives. All metrics are in `results/official/analysis/linear_review.csv`; the same comparisons are planned in advance for the new corpora of the [third stage](#third-stage-pair-properties).

Two runs on `puntuguese` did not learn: `random_dynamic` with `margin`, seed 42, and `real` with `contrastive`, seed 73. They are kept in every mean above, and the second lowers the value of `contrastive`. `primary.csv` also gives each affected comparison without that seed; none of them becomes a significant difference.

The clock of the training machine ran about 7 h 47 min ahead when it was checked near the end of the campaign, so dates in run files and commits may be ahead of real time. Training times come from a counter that does not depend on that clock.

## Supplementary results

These answer the questions of [step 8](#8-supplementary-campaigns). They do not replace the 40 planned tests. Differences are in percentage points of macro-F1, with 95% intervals. Only the ten-seed table is corrected for multiple tests.

**S3, ten seeds.** Models trained with pairs (mean of the pair strategies and losses) minus `individual` with `ce`:

| Corpus | Difference | 95% interval |
|---|---:|---|
| `puntuguese` | −0.16 | −1.21 to 0.89 |
| `fakebr` | 0.04 | −0.16 to 0.24 |
| `imdb_cad` | 0.10 | −0.31 to 0.51 |
| `paradetox` | −0.09 | −0.21 to 0.03 |

Of the 32 main comparisons with all the data, none shows a difference, 13 show equivalence and 19 are inconclusive, 8 of them on `fakebr`, where equivalence is not assessed. Six of the seven official equivalences hold; the one between a partner in the batch and a balanced batch on `imdb_cad` becomes inconclusive. The new seeds repeat the training, not the evaluation set.

**S3, external sets.** Pairs minus `individual` with `ce`, five new seeds: −0.71 (−1.63 to 0.21) on `amazon_polarity` and 1.10 (−1.99 to 4.19) on `civil_comments`.

**S1, scarce data.** `margin` and `logistic` give no consistent gain with 10, 25 or 50% of the data: 4 of 96 intervals exclude zero, in both directions.

**S2, `fakebr` without surface cues.** Transformers lose about 0.8 points without capitals and final, repeated or quotation marks, and about 2 points without any punctuation. The intervals of the pair effect include zero in both variants.

**S4, equal updates.** With the number of updates of the full training set, 10 and 25% of the data are still worse than 100%: 31 of 32 intervals exclude zero. More updates give no consistent gain.

**Behaviour behind the means.** An exploratory analysis of the ten-seed runs, with no new training, asks whether equal means hide different errors. Values are not corrected for multiple tests.

- **Corrected and introduced errors.** Between two conditions, the share of texts that become right is close to the share that become wrong. The exception is `real` with `contrastive` on `puntuguese` (6% against 9%), which includes the run that did not learn. On `puntuguese`, 10 to 15% of the decisions change between conditions, and 10 to 19% change between two seeds of the same condition.
- **Excess of changes.** Changes beyond those between seeds are at most 0.54 points, on `puntuguese`. Of 40 comparisons, 7 have p below 0.05 and none would remain after the Holm correction.
- **Consistency of pairs.** Of 200 contrasts, 1 interval excludes zero: on `puntuguese`, original partners give 1.87 points more pairs that are ordered correctly but lie on the same side of the threshold (0.52 to 3.21) than random partners.
- **Properties of the evaluated pair.** Of 728 intervals by band of similarity, edits, length difference and difficulty, 4 exclude zero, fewer than the 5% expected by chance.
- **Similarity of the training partners.** Performance has no slope over the similarity between partners: all 32 intervals include zero.

The tables are in `results/supplementary/analysis/behaviour/`.

All comparisons are in `results/supplementary/analysis/`.

## Third stage: pair properties

The first stages compared strategies on whole corpora. This stage asks when pairs could matter: with other relations in Portuguese, with closer or more distant partners, with the original partner against an equally close one, and under the conditions of a published method that reports a gain. This section, up to [its results](#results-of-the-third-stage), was committed before any confirmatory model was trained. Searches on validation data had already run; the first of them started a few minutes before the first version of the plan was saved. Portuguese and English are never mixed in training, evaluation or in one number.

| Campaign | Question | Data | Seeds | Transformers |
|---|---|---|---:|---:|
| `p1_portuguese_pairs` | What do balance, organisation in pairs, the original partner and an objective that reads it each contribute on two more Portuguese relations? | `multiblimp_pt`, `porsimplessent`; also `museum_pt` for evaluation | 10 | 280 |
| `p2_pair_closeness` | Does the original partner matter when pairs are close, and when they are distant? | halves of the training pairs of `puntuguese`, `imdb_cad` and `paradetox` | 10 | 300 |
| `p2_matched_partner` | Is the original partner better than another text at a similar distance? | `fakebr` | 10 | 20 |
| `p3_paircfr` | Is the gain reported by PairCFR reproduced, and which step produces it? | `imdb_cad`; four external sets | 30 with `contrastive`, 10 with `ce` | 160 |

### Four mechanisms, kept apart

| Mechanism | Comparison | Reads which text is the partner |
|---|---|---|
| Class balance of the batch | `balanced` − `individual`, `ce` | no |
| Organisation in pairs | `random` − `balanced`, `ce` | no |
| Original partner | `real` − `random`, `margin` | yes |
| Objective that reads the partner | `margin` − `ce`, `real` | yes |

`margin` and `logistic` compare the scores of two partners. `ce` and `contrastive` see pairs only through the composition of the batch, so the original partner changes little in them. The main tests of correspondence therefore use `margin` alone, and no main test averages loss functions. The comparisons of the official campaign stay as they were planned; the new ones apply only to this stage.

### Campaigns

**P1** trains `ce` with every strategy except `matched` and `random_dynamic`, `margin` with the pair strategies and `contrastive` with all but `dissimilarity`. `logistic` is left out because it asks the same question as `margin` and gave the same outcomes in the ten-seed tests. The traditional models run as references, and their relational versions have confirmatory tests, motivated by the losses seen in the [official campaign](#official-results).

**P2** splits the training pairs by the share of words edited between partners, inside quarters of text length, keeping whole groups together. Validation, test, classes and number of updates are the same in both halves. Inside a half, strategies use the same texts, so their difference is an experimental effect of the partner. The difference between halves is an association: the halves also differ in other properties, described below, and proximity was not assigned at random.

| Property, closest / farthest half | `puntuguese` | `imdb_cad` | `paradetox` |
|---|---:|---:|---:|
| Pairs | 991 / 990 | 853 / 850 | 4,125 / 4,123 |
| Share of edited words, median | 0.09 / 0.22 | 0.08 / 0.19 | 0.14 / 0.50 |
| Cosine between partners, mean | 0.971 / 0.943 | 0.973 / 0.954 | 0.960 / 0.917 |
| Word overlap (Jaccard), mean | 0.83 / 0.64 | 0.87 / 0.73 | 0.79 / 0.45 |
| Words per text, positive class, mean | 12.5 / 12.2 | 166.9 / 161.5 | 10.5 / 10.8 |
| Words per text, negative class, mean | 12.4 / 11.6 | 168.3 / 165.8 | 9.7 / 8.9 |
| ROC-AUC of length alone for the class | 0.51 / 0.54 | 0.49 / 0.48 | 0.57 / 0.64 |
| Edited words that replace a word | 84% / 57% | 61% / 48% | 37% / 38% |
| European Portuguese | 29% / 24% | – | – |

In `paradetox`, toxic texts are longer, more so in the farthest half, so length is a stronger cue there. Every comparison is repeated by the sign of the length difference of the test pairs. `fakebr` is out because of its ceiling, and `multiblimp_pt` because every pair differs in one word.

**P2, matched partners.** On `fakebr`, `matched` partners are not as close as the original ones in every respect: in standard deviations, −0.21 in cosine, −0.35 in word overlap, +0.23 in length difference and +0.20 in the share of edited words. What remains between `real` and `matched` mixes correspondence with these small differences. The relation is thematic, so the answer does not extend to minimal edits.

**P3** is an adapted reproduction of [PairCFR](https://aclanthology.org/2024.acl-long.646/) (Qiu et al., ACL 2024) for BERT base: learning rate 3e-5, 16 texts per batch, 350 tokens, up to 20 epochs with patience 5, lowest validation loss, trade-off 0.7, temperature 0.3, and a contrastive loss whose denominator has the positive and the texts of the other class. Its ShuffCAD is `individual` here and its PairCAD is `real`. `balanced` and `random` do not exist in the paper; they split its comparison into steps of balance, organisation in pairs and original partner.

| Point | Paper or its code | Here |
|---|---|---|
| Evaluation sets | whole sets: 207,000, 38,000, 10,300 and 1,820 texts | balanced samples of 6,000, 6,000, 6,000 and 1,800 texts, none repeated from the training corpus |
| In-domain test | IMDb, 67,000 reviews | not used, because it includes the source of the corpus; `imdb_cad` and `imdb_contrast` are reported |
| Training texts | 3,414 | 3,406, after the exclusions of this project |
| Seeds | 10 | 30 with `contrastive`, 10 with `ce`, other values |
| Learning rate, temperature, trade-off | searched by its authors | their selected values, no search |
| Batches of pairs | the same batches every epoch in a new order; the last incomplete one is dropped | pairs mixed into new batches every epoch; all are used |
| Weight decay of 0.1 | every parameter | not on biases and normalization |
| Text without a positive in the batch | counts as zero in the contrastive loss | left out of its mean |
| Precision | 32 bits | BF16 |
| Significance | paired t test over seeds | also counts the sampling of evaluation texts |

The points about batches, weight decay and missing positives follow the training code used in the whole project, are equal in all conditions, and were kept on purpose. In paired and balanced batches every text has a positive, so the last of them only concerns rare `individual` batches. The early stopping is that of the paper; each run records its updates and the selected epoch, because the validation loss includes the contrastive term and may select differently from `ce`.

The paper reports 0.51 points of accuracy between PairCAD and ShuffCAD on average. With the variation between seeds seen in S3, ten seeds would detect it with a probability of 0.37 and 30 seeds with 0.80 ([p3_power.md](docs/selection/p3_power.md)). The number of seeds and the size of the external sets were raised once, before any run, and will not be raised again. A result that is not significant does not refute the paper.

### Planned tests

Two-sided, with the Holm correction inside each family over its corpora. `primary.csv` also gives the correction over all tests of a campaign.

| Family | Comparison | Metric | Tests |
|---|---|---|---:|
| P1: B | `balanced` − `individual`, `ce` | macro-F1 | 2 |
| P1: O | `random` − `balanced`, `ce` | macro-F1 | 2 |
| P1: K | `real` − `random`, `margin` | macro-F1 | 2 |
| P1: U | `margin` − `ce`, `real` | macro-F1 | 2 |
| P1: T | `real` with `margin` − `individual` with `ce` | macro-F1 | 2 |
| P1: C | `real` − `random`, `margin` | Pair Exact Match | 2 |
| P1: LM | relational linear models with `real` − conventional versions | macro-F1 | 4 |
| P1: LP | relational linear models, `real` − `random` | macro-F1 | 4 |
| P2: Q1 | `real` − `random`, `margin`, inside each half | macro-F1 | 6 |
| P2: Q2 | `real` − `random`, `margin`, closest half − farthest half | macro-F1 | 3 |
| P2: M | `real` − `matched`, `margin` | macro-F1 | 1 |
| P2: ML | relational linear models, `real` − `matched` | macro-F1 | 2 |
| P3: R | `real` − `individual`, `contrastive`; `contrastive` − `ce`, `real` | mean accuracy on the four external sets | 2 |
| P3: D | `balanced` − `individual`, `random` − `balanced`, `real` − `random`, `contrastive` | same | 3 |

- **Status.** P1 is confirmatory: no test result of its corpora existed. P2 and P3 were specified before their results, on corpora whose other results were known, and are not independent confirmations of the official campaign.
- **Equivalence** in P1 uses the smaller of 0.010 and 10% of the validation error of `individual`/`ce` as margin. It is tested only if the interval expected from validation data fits inside the margin; otherwise the result is an estimate with its interval. In both corpora the expected 90% half-width (0.51 and 1.70 points) is larger than the margin (0.24 and 1.00), so P1 makes no equivalence test ([details](docs/selection/README.md#third-stage)).
- **Reading.** A difference, an equivalence and insufficient evidence are three outcomes. The last one does not show that two conditions are equal.
- **Everything else** is secondary: `ce` and `contrastive` versions of each comparison, similar and dissimilar partners, the comparisons of the official campaign, other metrics, external sets and strata.

Resources examined and not used: Gov-Lang-BR, Fake.Br-LLM and FakeTrue.BR-LLM, PolyTruth, and the sentence splits and joint levels of PorSimplesSent. In them, the same text appears with both labels, the class can be read from length or from the style of the generator, or too few pairs are in Portuguese.

### Results of the third stage

All 856 models (760 Transformers, 96 traditional) finished without failures, and the metrics were recomputed from the stored predictions. Of the 37 planned tests, 34 are inconclusive and 3 show a difference, all three against original partners in relational linear models. Differences are in percentage points with 95% intervals, which are not corrected; p-values have the Holm correction inside the family.

**P1, Transformers.** No planned test shows a difference. As announced before the runs, P1 cannot show equivalence either, so these are estimates with their intervals:

| Comparison | `multiblimp_pt` | `porsimplessent` |
|---|---|---|
| B: `balanced` − `individual`, `ce` | 0.43 (−0.11 to 0.97) | 0.89 (−1.18 to 2.97) |
| O: `random` − `balanced`, `ce` | −0.28 (−0.98 to 0.42) | 0.37 (−0.95 to 1.70) |
| K: `real` − `random`, `margin` | −0.00 (−0.52 to 0.52) | 0.55 (−1.25 to 2.34) |
| U: `margin` − `ce`, `real` | 0.15 (−0.36 to 0.65) | 0.41 (−0.63 to 1.45) |
| T: `real` with `margin` − `individual` with `ce` | 0.27 (−0.30 to 0.83) | 1.85 (−0.51 to 4.20) |
| C: as K, in Pair Exact Match | −0.09 (−1.04 to 0.86) | 0.95 (−2.51 to 4.40) |

Mean macro-F1 is 0.969 to 0.976 on `multiblimp_pt`, close to the ceiling, and 0.706 to 0.725 on `porsimplessent`.

**P1, relational linear models.** On `porsimplessent`, the relational logistic regression with original partners loses 2.94 points against the conventional one (−4.96 to −0.92, p = 0.023). With the correction over the 20 tests of P1, p = 0.114. The SVM loses 2.98 (−5.78 to −0.17, p = 0.115). On `multiblimp_pt`, where linear models stay below 0.58, no difference is detected, nor between original and random partners in either corpus.

**A secondary signal on `museum_pt`.** Models trained on `porsimplessent` with original partners rank the texts of this external set better than those with random partners: with `margin`, 2.43 points of ROC-AUC (1.18 to 3.68) and 1.45 of macro-F1 (0.01 to 2.88). The sign is the same with `ce` and `contrastive`. This was not a planned test. It remains after a Holm correction over the 36 secondary comparisons of ROC-AUC on that set, but not in macro-F1, nor over all 844 comparisons of P1 (p = 0.067), and it does not appear on the test set of `porsimplessent` itself (0.33, −0.65 to 1.32). Macro-F1 on `museum_pt` is only 0.58 to 0.61. It is a hypothesis for other data, not a finding.

**P2, closest and farthest halves.** `real` − `random` with `margin`; none of the nine tests shows a difference:

| Corpus | Closest half | Farthest half | Closest − farthest |
|---|---|---|---|
| `puntuguese` | −1.13 (−2.21 to −0.04) | −0.17 (−0.97 to 0.64) | −0.96 (−2.13 to 0.20) |
| `imdb_cad` | −0.03 (−0.81 to 0.74) | −0.03 (−0.56 to 0.50) | −0.00 (−0.95 to 0.95) |
| `paradetox` | −0.04 (−0.23 to 0.16) | −0.03 (−0.17 to 0.11) | −0.01 (−0.27 to 0.26) |

The first interval excludes zero, against the original partner, but p = 0.254 after the correction. One run did not learn, `real` with `ce` on the closest half of `puntuguese`, seed 21; it is kept and only affects secondary comparisons.

**P2, matched partners on `fakebr`.** With `margin`, `real` − `matched` is 0.13 (−0.09 to 0.34, p = 0.241) for the Transformer, near its ceiling. The relational linear models are worse with the original partner than with the matched one: −1.33 for the SVM (−2.07 to −0.60, p < 0.001) and −0.91 for the logistic regression (−1.68 to −0.15, p = 0.020). Both remain after the correction over the campaign. The small differences in closeness described above are not ruled out as part of the cause.

**P3, adapted reproduction of PairCFR.** Mean accuracy on the four external sets:

| Comparison | Seeds | Difference |
|---|---:|---|
| R: `real` − `individual`, `contrastive` (PairCAD − ShuffCAD) | 30 | −0.22 (−1.08 to 0.64) |
| R: `contrastive` − `ce`, `real` | 10 | −0.27 (−1.33 to 0.79) |
| D: `balanced` − `individual`, `contrastive` | 30 | −0.19 (−1.11 to 0.73) |
| D: `random` − `balanced`, `contrastive` | 30 | 0.28 (−0.61 to 1.16) |
| D: `real` − `random`, `contrastive` | 30 | −0.31 (−0.99 to 0.37) |

The reported gain is not reproduced, and it is not refuted: 0.51 points lies inside the interval. The precision was also lower than planned. The difference varied by 2.29 points between seeds, against 0.87 assumed and 1.18 in the least favourable case, so the probability of detecting 0.51 points was about 0.2 and not 0.8. The number of seeds was not raised, as decided beforehand. No external set alone shows a difference in accuracy.

**Strata.** Repeating the comparisons by length cue, phenomenon, and wrong forms seen in training gives no consistent pattern. In P1, 4 of 672 intervals exclude zero, and in P2, 30 of 456, without correction; many of these measures overlap.

## Tables and figures

![Differences in macro-F1 for the main comparisons, by corpus](results/report/figures/main_comparisons.png)

Differences in macro-F1 with 95% intervals, not corrected for multiple tests; the corrected p-values are in `main_comparisons.csv`. The grey band is the equivalence margin, which `fakebr` does not have. Each corpus has its own horizontal scale.

All tables are CSV files in `results/report/tables/`. Means and standard deviations over seeds are macro-F1 from 0 to 1; differences, their intervals and margins are in percentage points.

| Table | Content |
|---|---|
| `transformers_full_data.csv` | Transformers with all the data, five official seeds |
| `transformers_ten_seeds.csv` | the same with ten seeds (S3) |
| `transformers_reduced_data.csv` | 10, 25 and 50% of the data; `source` tells the official campaign from S1 |
| `transformers_equal_updates.csv` | 10 and 25% of the data with the updates of 100% (S4) |
| `traditional_models.csv` | TF-IDF models, conventional and relational |
| `fakebr_variants.csv` | `fakebr` with reduced cues and without punctuation (S2) |
| `external_sets.csv` | evaluation on other corpora (S3) |
| `main_comparisons.csv` | the 40 planned tests, beside their repetition with ten seeds |
| `linear_comparisons.csv` | relational against conventional linear models |
| `external_comparisons.csv` | main comparisons on other corpora, macro-F1 and ROC AUC |
| `third_stage_tests.csv` | the planned tests of P1, P2 and P3 |
| `portuguese_pairs_levels.csv`, `pair_closeness_levels.csv` | macro-F1 of every condition of P1 and P2 |
| `paircfr_accuracy.csv` | accuracy of every condition of P3, by set |

The figures are in `results/report/figures/`, as PDF and PNG, and the values drawn in each one are in `data/<figure>.csv`. Bars are 95% intervals.

| Figure | Content |
|---|---|
| `main_comparisons` | main comparisons with five and ten seeds |
| `learning_curves` | macro-F1 by share of training data, cross-entropy |
| `equal_updates` | the same share of data with fewer or equal updates; at 100% both are the same runs |
| `linear_comparisons` | relational minus conventional linear models, by type of partner |
| `surface_readers` | models that read only surface features against models that read the text |
| `fakebr_variants` | `fakebr` as published, with reduced cues and without punctuation |
| `external_comparisons` | main comparisons on other corpora: ten seeds on `imdb_contrast`, five new seeds on the others |
| `portuguese_pairs` | planned comparisons of P1 |
| `pair_closeness` | original partners against random partners in each half of P2 |
| `paircfr` | planned comparisons of P3, by set and on average |

The Markdown files in `results/official/summary/` show the same tables as the CSV files beside them.

## Limitations

- Each corpus has its own kind of relation and may have its own architecture, so differences between corpora cannot be attributed to language or relation alone.
- Validation macro-F1 on `fakebr` is above 0.99 for conventional training, which leaves little room for differences between strategies. Its classes also differ in surface features such as final punctuation.
- 5 to 15% of the `fakebr` texts exceed 512 tokens and are truncated.
- In `paradetox`, more than half of the neutral texts and none of the toxic ones contain capital letters. Its texts are lowercased for every model.
- `imdb_contrast` is not independent of `imdb_cad`: its original reviews are in that test set, by design of its authors. Only its edited members are new texts.
- `fakebr` is a thematic control, not a case of edited pairs, and its results say nothing about minimal edits. It was part of the 40 planned tests and of their Holm families, which are not recomputed, but it is not a replication of an effect on edited pairs.
- The Holm families of the official campaign and of P2 join corpora of both languages. This corrects for the number of tests and mixes no effect.
- One learning rate per corpus serves every strategy. If a strategy works best at another rate, its comparison reflects that choice; see the check in [docs/selection/](docs/selection/).
- The 31 test articles of `porsimplessent` limit its precision, whatever the number of seeds.
- P3 was planned with the variation between seeds seen on other external sets. The observed one was almost twice the least favourable assumption, so its intervals are wide.
- The author partitions of `puntuguese` share some question openings with different answers.
- The external sets change domain, length and annotation at the same time, so a drop in performance has no single cause. No suitable Portuguese set was found for `puntuguese` and `fakebr`.
- The search for settings is small, and settings chosen on the full training set are reused for the reduced subsets.
- Fine-tuning can collapse to a single predicted class. Such runs are kept, and the summaries count them in `single_class_runs`.
- Smaller subsets also receive fewer updates, so the effect of the amount of data is not isolated from the length of training.
