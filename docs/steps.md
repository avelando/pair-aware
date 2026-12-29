# Steps

States: `pending`, `in progress`, `in review`, `done`, `blocked`. At most three subagents run at once; only independent steps run in parallel. Lead agent: Claude Opus 5.6. Subagents: Claude Sonnet 5.6 (medium) or Codex GPT-6.2-Sol (medium).

| Step | Objective | Depends on | Responsible | State |
|---|---|---|---|---|
| STEP-001 | Server diagnosis, repository and container setup | – | Lead | done |
| STEP-002 | Review of context materials, protocol draft and module contracts | – | Lead | done |
| STEP-003 | Corpus acquisition, standardization, splits and audit | 001, 002 | Claude Sonnet 5.6 (medium) | done |
| STEP-004 | Pairing, objectives, models and training loop | 001, 002 | Claude Sonnet 5.6 (medium) | done |
| STEP-005 | Metrics, traditional baselines and result aggregation | 001, 002 | Claude Sonnet 5.6 (medium) | done |
| STEP-006 | Experiment matrix, runner, isolation and resume | 003, 004, 005 | Claude Sonnet 5.6 (medium) | in progress |
| STEP-007 | Integration tests and lead review of the pipeline | 006 | Lead | pending |
| STEP-008 | Resource benchmark | 007 | Lead | in progress |
| STEP-009 | Portuguese pilot: baselines and one Transformer | 008 | Lead | pending |
| STEP-010 | Limited tuning on train and validation | 009 | Lead | pending |
| STEP-011 | Size the official matrix and report limits to the user | 010 | Lead | pending |
| STEP-012 | Freeze configuration and record the commit | 011 | Lead | pending |
| STEP-013 | Official traditional baselines | 012 | Lead | pending |
| STEP-014 | Official Transformer matrix | 012 | Lead | pending |
| STEP-015 | Official reduced-data runs | 014 | Lead | pending |
| STEP-016 | Aggregation, tables and validation of official results | 013, 014, 015 | To assign | pending |
| STEP-017 | Reproduction guide, cleanup, container shutdown, merge to `main` | 016 | Lead | pending |
| STEP-018 | Independent audit of the committed code | 003, 004, 005 | Codex GPT-6.2-Sol (medium) | in progress |

## Details

### STEP-001
- **Description:** check tools, authentication, Git state, hardware, quotas; build the rootless container; define `.gitignore`.
- **Deliverables:** `containers/Containerfile`, `compose.yaml`, `uv.lock`, `.gitignore`, `docs/environment.md`.
- **Acceptance:** image builds; PyTorch sees the GPU in the container; corpora and artifacts are ignored by Git.

### STEP-002
- **Description:** identify reusable code, hyperparameters and corpora in the supplied materials; define protocol and interfaces.
- **Deliverables:** `docs/protocol.md`, `docs/architecture.md`, `src/pair_aware/schema.py`.
- **Acceptance:** every module has a defined interface and file owner.

### STEP-003
- **Description:** download pinned versions, convert to the shared schema, keep one-to-one pairs, split by group, audit.
- **Deliverables:** `src/pair_aware/data/`, `configs/corpora.yaml`, `docs/corpora.md`, tests.
- **Acceptance:** two members per pair, no group crossing partitions, no cross-partition duplicates, no contradictory labels, exclusions counted, raw files checksummed and unmodified.

### STEP-004
- **Description:** pair construction for all strategies, relational objectives, model loading, deterministic training loop.
- **Deliverables:** `src/pair_aware/{pairing,losses,models,training}/`, tests.
- **Acceptance:** equal exposure and update counts across strategies; losses match hand-computed values; same seed gives the same result.

### STEP-005
- **Description:** instance and pair metrics, traditional classifiers, pairwise linear baselines, run writer, aggregation.
- **Deliverables:** `src/pair_aware/{evaluation,baselines,results}/`, tests.
- **Acceptance:** metrics match hand-computed values including ties; aggregation reports mean and standard deviation over seeds.

### STEP-006
- **Description:** expand the matrix from configuration, run sequentially, resume by fingerprint, separate exploratory from official.
- **Deliverables:** `src/pair_aware/experiments/`, `configs/*.yaml`, tests.
- **Acceptance:** exploratory mode cannot load test data; official mode refuses an unfrozen configuration or dirty tree.

### STEP-007
- **Description:** end-to-end check on small samples and code review.
- **Deliverables:** integration tests, fixes.
- **Acceptance:** full test suite passes in the container.

### STEP-008
- **Description:** short timing and memory measurements per model and sequence length.
- **Deliverables:** measurements in `docs/environment.md`.
- **Acceptance:** VRAM, RAM and time per update known for each corpus and model.

### STEP-009
- **Description:** pilot on Puntuguese with train and validation only.
- **Deliverables:** exploratory runs (not versioned), fixes.
- **Acceptance:** losses decrease, all conditions complete, metrics are consistent.

### STEP-010
- **Description:** choose relation weight, learning rate, epochs and baseline parameters on validation.
- **Deliverables:** `configs/official.yaml` candidate, selection record.
- **Acceptance:** every choice is traceable to validation results.

### STEP-011
- **Description:** estimate official cost from measured times; propose reductions if needed.
- **Deliverables:** cost table, user notice.
- **Acceptance:** matrix fits the reserved resources or the user has decided on a reduction.

### STEP-012
- **Description:** lock corpora, partitions, models, strategies, objectives, hyperparameters, metrics and seeds.
- **Deliverables:** frozen `configs/official.yaml`, corpus hashes, commit in `docs/protocol.md`.
- **Acceptance:** runner accepts the frozen configuration.

### STEP-013 to STEP-015
- **Description:** official runs from pretrained weights, sequential, five seeds.
- **Deliverables:** `results/official/`.
- **Acceptance:** no missing runs; failures documented; no configuration change after the freeze.

### STEP-016
- **Description:** metrics, means, standard deviations, tables, confusion matrices; recompute metrics from stored predictions.
- **Deliverables:** `results/official/summary/`.
- **Acceptance:** recomputed metrics equal the stored ones.

### STEP-017
- **Description:** final documentation, removal of dispensable artifacts, merge.
- **Deliverables:** `README.md`, stable `main`.
- **Acceptance:** documented commands reproduce a run; no idle containers or CUDA processes.

### STEP-018
- **Description:** read-only audit by a model other than the ones that wrote and reviewed the code; covers leakage, fairness across strategies, losses, metrics, reproducibility and test quality.
- **Deliverables:** report to the lead; confirmed defects fixed before the pilot.
- **Acceptance:** every confirmed defect is fixed or its rejection is justified.
