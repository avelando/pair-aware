# Architecture and module contracts

Package root: `src/pair_aware/`. A contract changes only through the lead agent.

## Conventions

- Labels: 1 is the positive class, 0 the negative class. A score is a signed value with natural threshold 0; a score of exactly 0 is predicted negative.
- A pair batch is laid out as `[p1..pk, n1..nk]`.
- Prediction columns: `example_id, pair_id, label, score, probability`. Text never reaches a result file.
- Code is in English, without comments or docstrings; explanations live in `docs/`. Third-party licence notices are kept.
- Functions are small and typed. `ruff format`, `ruff check` and `mypy` settings are in `pyproject.toml`.
- Everything runs in the project container.

## Data layout

| Path | Content | Read by |
|---|---|---|
| `data/raw/<corpus>/` | Unmodified source files | preparation and integrity audit |
| `data/development/<corpus>/train.jsonl`, `validation.jsonl` | Development partitions | everything |
| `data/evaluation/<corpus>/test.jsonl` | Test partition | preparation, integrity audit, authorized official runs |
| `data/manifests/<corpus>.json` | Counts, exclusions, SHA-256 of each file; no text | everything |
| `data/audit/<corpus>.json` | Integrity audit over all partitions | people |
| `artifacts/diagnostics/` | Descriptive analysis of development data | people |

Exploratory containers mount `data/development` and `data/manifests` only. `data/raw` and `data/evaluation` are absent from them, so no flag or direct module call can read test texts there.

Rows have the columns of `schema.EXAMPLE_COLUMNS`.

## `schema.py`, `paths.py` (STEP-021)

- `load_development(corpus, root=DEVELOPMENT_DIR) -> tuple[DataFrame, DataFrame]`: train and validation. There is no function in `schema.py` that reads a test file.
- `require_split(frame, split)`: raises if a row belongs to another partition.
- `paths.py`: `DEVELOPMENT_DIR`, `EVALUATION_DIR`, `MANIFEST_DIR`, `RAW_DIR`, `AUDIT_DIR`, `ARTIFACTS_DIR`, `OFFICIAL_DIR`.

## `data/` (STEP-021)

- `data.prepare --corpus NAME|all`, `data.audit --corpus NAME|all` (integrity, all partitions), `data.analysis --corpus NAME|all` (descriptive, development only).
- `data.representation`: truncation and collision diagnostics for tokenizers and for TF-IDF, development only.
- `text.model_input(text, lowercase) -> str` is the exact text given to every model. `lowercase_input` is a corpus property in `configs/corpora.yaml`.

## `pairing/` (STEP-022)

- Strategies with partners: `random`, `random_dynamic`, `similarity`, `dissimilarity`, `real`.
- `build_pairs(train, strategy, seed, similarity=None) -> DataFrame[positive_id, negative_id]` for one table; `build_epoch_pairs(train, seed, epochs) -> list[DataFrame]` for `random_dynamic`.
- `ensure_embeddings(texts, store_dir) -> int` encodes the training texts that are not stored yet, one vector per text. It is the only step that needs the encoder, and runs before a campaign.
- `resolve_pairs(train, strategy, seed, epochs, store_dir, embed=None, *, require_prepared=False) -> PairArtifact` is the entry point of the runner. `PairArtifact` has `tables` (one table, or one per epoch), `sha256`, `key` and `record` (strategy, seed if used, encoder identity, parameters, diagnostics). A stored artifact is reused only if its key matches the content of the training rows, the strategy, the seed, the encoder revision and parameters, and the hash of the pairing sources, and its checksum is intact. With `require_prepared=True` nothing is built: a missing or damaged table raises `PairsNotPreparedError`. Campaign runs always use it.
- `select_fraction(train, fraction, seed)`.
- `describe_pairs(train, pairs, embeddings) -> dict`: semantic, lexical and length statistics.

## `losses/`, `models/`, `training/` (STEP-022)

- `RelationalObjective(name, ce_weight, relation_weight, margin, temperature)`. `margin` and `logistic` need partners; `ce` and `contrastive` accept every strategy.
- `train_classifier(config, train, validation, pairs, on_progress=None) -> TrainingResult`; `pairs` is `None`, one table, or one table per epoch.
- Strategies without partners: `individual` (shuffled batches) and `balanced` (as many positives as negatives per batch, drawn independently).
- `on_progress(event: dict)` receives `phase` (`train` or `validation`), `epoch`, `epochs`, `step`, `steps` where `step` counts updates over the whole run.
- `TrainingResult` also has `tokens_processed`, `padded_tokens_processed`, `optimizer_steps_at_best`, `examples_at_best`.

## `baselines/` (STEP-023)

- Individual: `tfidf_logreg`, `tfidf_linear_svm`, `tfidf_rbf_svm`, `tfidf_random_forest`, `tfidf_ensemble`. Relational: `pairwise_logreg`, `pairwise_linear_svm`.
- `train_baseline(name, train, pairs, seed, params, rebuild_pairs=None) -> Baseline` with `score(texts)`, `probability(texts)`, `record` (calibration, convergence and offset data). `rebuild_pairs(subset) -> DataFrame` gives the pairs of a calibration fold and is required by relational models.

## `evaluation/` (STEP-023)

- `evaluate(predictions, threshold=0.0) -> dict`; `fit_threshold(predictions) -> float`; `evaluate_subset(predictions, example_ids, threshold=0.0) -> dict` for instance metrics on part of a set.

## `experiments/`, `results/` (STEP-024)

A campaign is one YAML file in `configs/`, run once per device. Outputs go to `artifacts/exploratory/<campaign>/` or `results/official/runs/`.

A running campaign keeps `artifacts/campaigns/<campaign>-<device>/`:

| File | Content |
|---|---|
| `state.json` | `campaign_id, campaign, device, mode, config, commit, container, status, started_utc, updated_utc, finished_utc, total, done, skipped, failed, current, run_seconds, message` |
| `plan.json` | `campaign_id` and `runs`: every fit planned for this device, in execution order, including those already complete. Written before the first `state.json` of a launch |
| `events.jsonl` | One line per state change and per run, with `time_utc`, `event`, `identity`, `seconds`, `message` |
| `launch.json` | Written by `tools/campaign.py`: configuration, mode and device, used by `resume` |
| `control` | Written by the user tools; `drain` means stop after the current run |

- `status`: `running`, `drained`, `interrupted`, `finished`, `failed`.
- `updated_utc` is a heartbeat written at least every 5 seconds by a separate thread, also when no metric changes. A campaign is considered lost only when its container is gone, or when the heartbeat is older than 60 seconds.
- `current`: `identity`, `started_utc`, `phase`, `epoch`, `epochs`, `step`, `steps`, or `null`.
- An identity is an object with `corpus`, `model`, `strategy`, `loss`, `configuration`, `seed`, `fraction`, in `plan.json`, in `current` and in events.
- Run events are `run_finished`, `run_skipped` (complete before this launch, with its recorded duration) and `run_failed`. `total` is the number of planned runs; `done`, `skipped` and `failed` refer to the current launch.
- `run_seconds`: mapping `corpus/model/configuration` to the durations of finished runs.
- Files are replaced atomically.

## `tools/` (STEP-025)

Host scripts that only start and stop containers of this project and read the files above. They import nothing that is part of the source hash.

- `campaign.py`: `start`, `status`, `pause`, `resume`, `stop`, `logs`, `failures`, `pending`.
- `watch.sh`: live interface over all campaigns, in a read-only container. It reads the plan and never expands a configuration itself.
