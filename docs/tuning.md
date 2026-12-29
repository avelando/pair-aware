# Tuning procedure

STEP-010. Everything here uses train and validation only, with seeds 7 and 11, which are not official seeds. Exploratory results stay on the server and are not versioned; this file records the rules and the selected values.

The rules below were written before the results were read.

| Stage | Configuration | Grid | Selection rule |
|---|---|---|---|
| 1. Learning rate | `configs/tuning_learning_rate.yaml` | 2e-5, 3e-5 | `individual`/`ce` only, so the choice favours the conventional baseline if anything. One value per corpus: highest validation macro-F1, averaged over seeds and base-size models. Ties within 0.001 go to 2e-5 |
| 2. Traditional baselines | `configs/tuning_baselines.yaml` | n-grams (1,1) or (1,2); stopwords kept or removed; C 0.1, 1, 10; forest depth 15, 50 | One setting per baseline for all corpora: highest validation macro-F1 averaged over corpora and, for pairwise models, over the three pair strategies |
| 3. Relation weight | `configs/tuning_relation_weight.yaml` | ranking losses 0.5, 1, 2; contrastive 0.43, 1, 2.33 (PairCFR trade-offs 0.3, 0.5, 0.7) at temperature 0.3 | One weight per loss for all corpora: highest validation macro-F1 averaged over corpora, the three pair strategies and seeds, with the language-specific base model. The same weight is used by every strategy |

Fixed without tuning: 5 epochs (validation macro-F1 levelled off within 5 epochs in the pilot), 16 texts per batch, weight decay 0.01, warmup 0.1, gradient norm 1.0, margin 1.0, temperature 0.3.
