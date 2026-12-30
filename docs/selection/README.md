# Selection of models and settings

How the models and settings of the official experiments were chosen. Only training and validation data were used. The rules were committed before the results they govern were read.

| File | Content |
|---|---|
| [e1_models.md](e1_models.md) | Transformer and learning rate of each corpus |
| [e2_relation.md](e2_relation.md) | parameters of the relational objectives and the objective used on reduced data |
| [e3_controls.md](e3_controls.md) | control strategies with the chosen settings, descriptive only |
| [e4_traditional.md](e4_traditional.md) | settings of the traditional models |
| [surface_controls/](surface_controls) | settings of the models that read only surface features |

The `.json` files hold the same choices and are the input of `configs/official.yaml`.

## Rules

Only train and validation. The selection metric is validation macro-F1 at the natural threshold, averaged over seeds. General rules:

- **Tie:** settings within 0.002 of the best mean are tied. Between models, the tie goes to the lower mean run time. Between settings, it goes to the one nearest the middle of the grid, adding the distances of all parameters in grid positions, then to the smaller values in the order in which the parameters are listed, with removal of stop words before keeping them.
- **Stability:** a setting is discarded if a run fails or predicts a single class in any seed. Standard deviations are reported with every choice.
- **Grid edge:** if the choice lies on an edge of a grid with three or more values, the grid is extended once by one value on that side: learning rate 1e-5 or 7e-5; weight of `margin` and `logistic` 0.25 or 4; weight of `contrastive` 0.25 or 4; C 0.01 or 100.
- **Application:** `tools/choose_settings.py` applies these rules to complete campaigns and writes the tables of `docs/selection/`.
- **Configurations:** `tools/build_configs.py` writes the E3 and official campaigns from the files of `docs/selection/`; a test compares them with the official matrix.
- **No repetition** of a search because its outcome is unfavourable to any strategy.

| Stage | Search | Conditions | Selection |
|---|---|---|---|
| E1 | Transformer and learning rate: BERTimbau base, BERTimbau large and mBERT for Portuguese; BERT base and mBERT for English; 2e-5, 3e-5, 5e-5 | `individual`/`ce`, 3 seeds | per corpus, the best rate of each model, then one model. BERTimbau large is chosen only if it exceeds the best of the other models by more than 0.005 |
| E2 | Relation parameters with the model and rate of E1: `margin` w 0.5, 1, 2 and m 1, 2; `logistic` w 0.5, 1, 2; `contrastive` w 0.43, 1, 2.33 and temperature 0.1, 0.3 | `random`, `similarity`, `real`; also `individual` for `contrastive`; seeds 7 and 11 | per corpus and loss, one setting for all strategies: highest mean over the strategies, including `individual` for `contrastive` |
| E3 | Candidate strategies and controls with the chosen settings, in the losses they have in the official matrix, seeds 7 and 11 | `balanced`, `random_dynamic`, `dissimilarity` | descriptive; no setting depends on it |
| E4 | Traditional models: n-grams (1,1), (1,2); stop words kept or removed; C 0.1, 1, 10; forest depth 15, 50 | all seven models | per corpus. An individual linear model and its relational counterpart share one setting: the highest mean of the individual score and the mean relational score over strategies |
| E5 | Relational loss for reduced data | results of E2 | the loss among `margin`, `logistic` and `contrastive` with the highest mean over corpora of its selected setting; if `contrastive`, its `individual` control is added |

Search ranges follow the literature: learning rates and `[CLS]` representation from CAD and PairCFR; SupCon weight written as `w = λ / (1 - λ)` for PairCFR's trade-off λ of 0.3, 0.5 and 0.7, with temperature near its value for sentiment, 0.3; `logistic` is the RankNet cost; TF-IDF and forest settings from the pun detection ensemble.

## Selected settings

Written to `configs/official.yaml` by `tools/build_configs.py` from the files of `docs/selection/`. The same setting serves every strategy and fraction of a corpus. In that file and in the results, `selected` in the name of a configuration refers to these values.

| Corpus | Model | Learning rate | `margin` | `logistic` | `contrastive` |
|---|---|---|---|---|---|
| `puntuguese` | BERTimbau large | 3e-5 | w 0.5, m 2 | w 0.5 | w 1, temperature 0.1 |
| `fakebr` | BERTimbau base | 5e-5 | w 1, m 1 | w 1 | w 1, temperature 0.1 |
| `imdb_cad` | BERT base | 5e-5 | w 1, m 2 | w 1 | w 1, temperature 0.3 |
| `paradetox` | BERT base | 3e-5 | w 1, m 1 | w 1 | w 1, temperature 0.1 |

E5 selected `contrastive` as `R`, with a mean over corpora of 0.9242, against 0.9225 for `margin` and 0.9212 for `logistic`. This mean includes the `individual` control, as fixed for E2. `random_dynamic` therefore uses `margin`. The differences are small and only decide which objective is trained on reduced data; they are not a result.

The extension of E2 tested weight 0.25 on `puntuguese` for `margin` and `logistic`, and the choice stayed at 0.5.

## Surface-only controls

Logistic regression, decision tree and random forest that read 22 properties of length, punctuation, capitalization and characters, and no words. They show how far each corpus can be classified without its content. Regularization (0.1, 1, 10), tree depth (3, 5, 8) and forest depth (5, 10, 20) were chosen by validation macro-F1, one seed, before any evaluation on test. Models read the same text as the classifiers, which is lowercase for `paradetox`; its original capitalization is shown apart.

| Corpus | Best model with all features, validation macro-F1 | Strongest group of features |
|---|---|---|
| `puntuguese` | 0.546 | length, 0.541 |
| `fakebr` | 0.912 | punctuation, 0.891 |
| `imdb_cad` | 0.549 | length, 0.526 |
| `paradetox`, lowercase | 0.658 | length, 0.704 |
| `paradetox`, original capitalization | 0.792 | capitalization, 0.768 |

A property that predicts the label shows that a shortcut is available, not that a classifier uses it.
