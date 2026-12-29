# Architecture and module contracts

Package root: `src/pair_aware/`. `schema.py` and `paths.py` are shared and change only through the lead agent.

| Module | Owner step | Public interface |
|---|---|---|
| `data/` | STEP-003 | `python -m pair_aware.data.prepare --corpus NAME\|all`, `python -m pair_aware.data.audit --corpus NAME\|all` |
| `pairing/` | STEP-004 | `build_pairs(train: DataFrame, strategy: str, seed: int, similarity: ndarray \| None = None) -> DataFrame[positive_id, negative_id]`; `select_fraction(train, fraction, seed) -> DataFrame` |
| `losses/` | STEP-004 | `RelationalObjective(name, ce_weight, relation_weight, margin, temperature)`; call with `logits, labels, embeddings` |
| `models/` | STEP-004 | `load_classifier(name, revision)`, `load_tokenizer(name, revision)`; output has `logits` and `embedding` |
| `training/` | STEP-004 | `train_classifier(config: TrainingConfig, train, validation, pairs) -> TrainingResult` with `predict(texts) -> (scores, probabilities)` |
| `evaluation/` | STEP-005 | `evaluate(predictions: DataFrame, threshold=0.0) -> dict`; `fit_threshold(predictions) -> float` |
| `baselines/` | STEP-005 | `train_baseline(name, train, validation, pairs, seed, params) -> object` with `score(texts)`, `probability(texts)` |
| `results/` | STEP-005 | run writer, aggregation and tables |
| `experiments/` | STEP-006 | matrix expansion, exploratory/official isolation, resume, CLI |

## Conventions

- Labels: 1 is the positive class, 0 the negative class. Score is a signed value with natural threshold 0.
- In a pair batch, positives and negatives are concatenated as `[p1..pk, n1..nk]`.
- Predictions have the columns `example_id, pair_id, label, score, probability`; text is never written to results.
- A run identity has `corpus, language, model, strategy, loss, configuration, seed`. `config["seed_dependent"]` states whether the model uses the seed.
- `metrics.json` holds the metrics at threshold 0; results with a validation-fitted threshold are under `fitted`, with the `threshold` used.
- Code is in English and contains no comments or docstrings. Third-party licence notices are kept.
- Everything runs in the project container: `podman compose run --rm cpu <command>`; only training jobs use `gpu`.

## Running campaigns

A campaign is one YAML file in `configs/`. All commands take `--config FILE`.

| Command | Purpose |
|---|---|
| `python -m pair_aware.experiments.plan` | List the planned runs |
| `python -m pair_aware.experiments.prepare_similarity` | Compute the similarity matrices; required before any `similarity` run |
| `python -m pair_aware.experiments.run --mode exploratory\|official` | Run sequentially; completed runs with the same fingerprint are skipped |
| `python -m pair_aware.experiments.freeze` | Write the lock file required by official mode |

Settings are layered: `defaults`, corpus, objective, override. Exploratory mode discards test rows while reading and writes to `artifacts/exploratory/<name>/`. Official mode needs a committed lock whose hashes match the configuration, corpora, sources, `uv.lock` and library versions, and a clean Git tree.

A similarity matrix is computed once and never overwritten, so all runs share it. Its hash and the hash of the pair table are stored in each run's `config.json`.
