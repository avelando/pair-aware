# Steps

States: `pending`, `in progress`, `in review`, `done`, `blocked`, `superseded`. A step is `done` only when the evidence column shows how its acceptance criteria were verified. At most three subagents run at once, each on one step, never on the same files.

Lead: Claude Opus 5.6 (high). Subagents: Claude Sonnet 5.6 (medium) or Codex GPT-6.2-Sol (medium).

## Current plan

| Step | Objective | Depends on | Responsible | State |
|---|---|---|---|---|
| STEP-019 | Review of the existing project, controlled shutdown and cleanup | – | Lead | done |
| STEP-020 | Environment: diagnosis, dependencies, static analysis, image | 019 | Lead | done |
| STEP-021 | Corpora: cleaning keys, separate partitions, audit, development analysis | 019 | Codex GPT-6.2-Sol (medium), grouping by the lead | done |
| STEP-022 | Pairing, objectives and training controls | 019 | Codex GPT-6.2-Sol (medium) | done |
| STEP-023 | Comparable baselines, calibration and metrics | 019 | Codex GPT-6.2-Sol (medium) | done |
| STEP-024 | Runner: isolation, preflight, manifest, integrity, resume, registry | 021, 022, 023 | Codex GPT-6.2-Sol (medium), launcher by the lead | done |
| STEP-025 | Campaign manager and live progress interface | 024 (state file contract) | Codex GPT-6.2-Sol (medium), launcher by the lead | done |
| STEP-026 | Integration tests, persistence test and independent audit | 024, 025 | Lead; audit by Codex GPT-6.2-Sol (medium) | done |
| STEP-027 | Development diagnostics, benchmark and pilot | 026 | Lead | done |
| STEP-028 | Exploratory campaigns and selection | 027 | Lead | done |
| STEP-029 | Official protocol, matrix, manifest and freeze | 028 | Lead | done |
| STEP-030 | Documentation and integration into `main` | 029 | Lead | done |
| STEP-031 | Official campaign | 030 | Lead | in progress |
| STEP-032 | Verification, summaries and versioned results | 031 | Lead | pending |
| STEP-033 | Final cleanup and reproduction check | 032 | Lead | pending |

### Refinement

Added on 2026-12-30 (`docs/refinement.md`). Technical steps deliver code, runs, tables and figures. Scientific steps decide methods, judge evidence and write conclusions. STEP-033 now closes the whole project and depends on 045.

| Step | Objective | Type | Depends on | Owner | State |
|---|---|---|---|---|---|
| STEP-034 | Statistical analysis plan and refinement plan | scientific | – | Lead | done, margins to be confirmed by the researcher |
| STEP-035 | Statistical module: contrasts, intervals, corrections, equivalence | technical | 034 | Agent, reviewed by the lead | pending |
| STEP-036 | Pair values, strata, agreement tables and sampling of cases | technical | 034 | Agent, reviewed by the lead | pending |
| STEP-037 | Surface-only controls | technical | 034 | Agent, reviewed by the lead | pending |
| STEP-038 | Runner changes for S2 and S4 | technical | 031 | Lead | pending |
| STEP-039 | Analyses A1 to A9 on the official results | technical | 032, 035, 036, 037 | Lead | pending |
| STEP-040 | Feasibility of external evaluation sets | scientific | 034 | Lead | pending |
| STEP-041 | Freeze and run S1 and S2 | technical | 032, 038 | Lead | pending |
| STEP-042 | Freeze and run S3, with external sets if accepted | technical | 040, 041 | Lead | pending |
| STEP-043 | Freeze and run S4 | technical | 042 | Lead | pending |
| STEP-044 | Verification and analysis of the supplementary campaigns | technical | 039, 043 | Lead | pending |
| STEP-045 | Interpretation, limits and conclusions | scientific | 039, 044 | Researcher | pending |

## Details

### STEP-019 – Review and shutdown
- **Deliverables:** `docs/review.md`; stopped campaigns; discarded artifacts removed.
- **Acceptance:** no project process or container running; every defect listed with a correction and a step.
- **Evidence:** the relation weight campaign stopped on SIGTERM at 95 of 162 runs without a partial write; no compute process left on the GPU; 609 exploratory runs, their logs and caches deleted; corpora, code, tests and model cache kept.

### STEP-020 – Environment
- **Deliverables:** `docs/environment.md`, `pyproject.toml`, `uv.lock`, `containers/Containerfile`, `compose.yaml`, new image.
- **Acceptance:** measured hardware, quotas and versions recorded; formatter, linter and type checker run in the image; GPU works in the image; container memory limits add up to less than the account limit.
- **Evidence:** measurements in `docs/environment.md`; image 1.1.0 ran `ruff`, `mypy` and a finite CUDA matrix product with BF16 support; planned limits of 14, 10 and 1 GiB against 32 GiB. The benchmark belongs to STEP-027.

### STEP-021 – Corpora
- **Deliverables:** `src/pair_aware/data/`, `src/pair_aware/schema.py`, `src/pair_aware/paths.py`, `configs/corpora.yaml`, tests, `docs/corpora.md`.
- **Acceptance:** findings R-01 to R-04 corrected; development code can run with the evaluation directory absent; every audit passes; raw checksums unchanged; counts before and after documented.
- **Evidence:** all six audits `OK`; the 7,210 raw files keep their SHA-256; analysis and representation ran in containers without `data/raw` and `data/evaluation`; counts in `docs/corpora.md`. The review of the lead added R-22 (shared articles in `fakebr`).

### STEP-022 – Pairing, objectives and training
- **Deliverables:** `src/pair_aware/{pairing,losses,models,training}/`, tests.
- **Acceptance:** findings R-05 to R-09 corrected; equal texts, batches and updates across strategies verified by tests; pair tables reproducible from the seed and invalidated by any change of input.
- **Evidence:** the data, pairing, baseline, loss and training tests gave 219 passed in the container; `ruff` and `mypy` clean. The first delivery was returned for two defects: embeddings cached per text list and a random stream shared by fractions and dynamic pairs.

### STEP-023 – Baselines and metrics
- **Deliverables:** `src/pair_aware/{baselines,evaluation}/`, tests.
- **Acceptance:** findings R-10 to R-13 corrected; no held-out text reaches the vectorizer or the estimator of its calibration fold; metrics equal hand-computed values.
- **Evidence:** 58 tests passed in the container; `ruff` and `mypy` clean. The lead restored lowercasing as the TF-IDF default and made it an explicit parameter.

### STEP-024 – Runner
- **Deliverables:** `src/pair_aware/{experiments,results}/`, tests.
- **Acceptance:** findings R-02 and R-14 to R-19 corrected; official mode refuses each inconsistency listed in the protocol; interrupted, corrupted and incompatible runs are recognised by tests.
- **Evidence:** 76 tests of the runner and results, including a miniature official campaign with an interruption, resume, verification and summary.

### STEP-025 – Campaign manager and interface
- **Deliverables:** `tools/`, tests.
- **Acceptance:** start, status, pause, resume, stop and logs work on a real campaign; the interface shows GPU and CPU campaigns at the same time with `tqdm` bars that move during a run.
- **Evidence:** both pilot campaigns were started, stopped, resumed and watched at the same time. The interface was changed to read the plan written by the runner.

### STEP-026 – Integration and audit
- **Deliverables:** end-to-end tests, `docs/code-audit.md` update.
- **Acceptance:** full suite passes in the container; a detached run survives the end of the session that started it; a killed run resumes; audit findings fixed or answered.
- **Evidence:** 345 tests passed in the container. Both pilot campaigns stopped in 2.5 s during a run, without a partial result or a process on the GPU, and resumed skipping the finished runs. They were then resumed from a separate user session that was killed with SIGKILL, and kept running. The first attempt showed that the container monitor belonged to the terminal of Orca; campaigns now start in their own user scope. A reboot was not tested; `resume` covers it. Audit answers in `docs/code-audit.md`.

### STEP-027 – Diagnostics, benchmark and pilot
- **Deliverables:** representation diagnostics in `docs/corpora.md`, benchmark in `docs/environment.md`, pilot configuration.
- **Acceptance:** truncation, collisions and pair statistics measured on development data; every strategy and loss completes; costs measured.
- **Evidence:** the pilot finished 78 of 78 runs without failures, with all strategies, losses and models; times and memory in `docs/environment.md`.

### STEP-028 – Exploratory campaigns
- **Deliverables:** configurations in `configs/`, tables in `docs/selection/`, `tools/choose_settings.py`.
- **Acceptance:** selection rules committed before the results are read; every official setting traceable to validation results.
- **Evidence:** E1 with 90 runs and 12 of extension, E4 with 1,008 and 200, E2 with 408 and 18, E3 with 40, all without failed runs. One run of E2 collapsed to a single class and its setting was discarded by the stability rule. The matrix was committed (64a7f6f) before the results of E2 were read, and a test compares `configs/official.yaml` with the selection files and the matrix.

### STEP-029 – Freeze
- **Deliverables:** `docs/protocol.md`, `configs/official.yaml`, lock and manifest.
- **Acceptance:** nothing provisional; reason recorded for each inclusion and exclusion.
- **Evidence:** 372 conditions, 1,748 fits and 2,185 evaluations frozen. A small official campaign with traditional models was rehearsed in an isolated copy, with validation data in place of the test set: 14 fits and 28 evaluations verified, resume without repetition, and refusal to start with a failing test report. Transformers were not rehearsed in official mode.

### STEP-030 – Integration into `main`
- **Deliverables:** complete `README.md` and `docs/`; merge.
- **Acceptance:** full suite passes; local `main` equals `origin/main`; previous `main` preserved by tag `v2.0.0`.
- **Evidence:** the official campaign refuses to start unless the full suite passed on the published commit of `main`; the report is bound to that commit.

### STEP-031 – Official campaign
- **Deliverables:** `results/official/`.
- **Acceptance:** every manifest entry complete; incidents documented.

### STEP-032 – Verification and summaries
- **Deliverables:** `results/official/summary/`.
- **Acceptance:** recomputed metrics equal the stored ones; no missing, unexpected or duplicated run.

### STEP-033 – Final cleanup
- **Deliverables:** clean working directory, final documentation.
- **Acceptance:** documented commands reproduce a run; no idle container or CUDA process.

### STEP-034 – Analysis and refinement plans
- **Deliverables:** `docs/analysis-plan.md`, `docs/refinement.md`.
- **Acceptance:** committed before the confirmatory results are read; status of each result declared.
- **Evidence:** the analysis plan was committed in fcb8071, on 2026-12-30 at 15:27, with 173 of 980 GPU runs finished, all of them on `puntuguese` and `fakebr`.

### STEP-035 – Statistical module
- **Deliverables:** `src/pair_aware/analysis/`, tests.
- **Acceptance:** recovers known differences and variances in synthetic data; interval coverage between 0.93 and 0.99 in simulation; Holm and equivalence equal hand-computed values; group members are always resampled together.
- **Cost:** CPU, minutes.

### STEP-036 – Pairs, strata and errors
- **Deliverables:** tables per pair and per stratum, agreement tables, reproducible sample of cases.
- **Acceptance:** limits of strata come from training data; counts add up to the test set; no text in versioned files.

### STEP-037 – Surface-only controls
- **Deliverables:** features, models and tables kept apart from the main conditions.
- **Acceptance:** features and settings chosen without test data; no lexical content among the features.

### STEP-038 – Runner changes
- **Deliverables:** fixed number of updates; neutralized variant of `fakebr`.
- **Acceptance:** a run of the official configuration gives the same predictions as before the change; ids and partitions of the variant equal the original.

### STEP-039 – Analyses of the official results
- **Deliverables:** `results/official/analysis/`.
- **Acceptance:** all 40 tests and secondary analyses present; one command regenerates every table.

### STEP-040 – External sets
- **Deliverables:** source, licence, labels, balance, overlap and decision for each candidate.
- **Acceptance:** each decision justified without looking at any model result.

### STEP-041 to 043 – Supplementary campaigns
- **Deliverables:** configuration, lock, manifest and `results/supplementary/`.
- **Acceptance:** same preflight and verification as the official campaign; started from published `main`; one training at a time on the GPU.
- **Cost:** 3.7 h, 10.3 h and 5.1 h of GPU.

### STEP-044 – Supplementary analysis
- **Acceptance:** reported apart from the confirmatory analysis.

### STEP-045 – Interpretation
- **Acceptance:** each conclusion points to a table and states its status of evidence and its limits.

## Planning history

The revised brief of 2026-12-29 replaced the first plan. No step of the first plan is counted as done under the new criteria.

| First plan | Objective | State then | Continued in |
|---|---|---|---|
| STEP-001, 008 | Environment and benchmark | done | reopened as 020 and 027 |
| STEP-002 | Protocol and contracts | done | rewritten in 019 and 029 |
| STEP-003 | Corpora | done | reopened as 021 |
| STEP-004 | Pairing, objectives, training | done | reopened as 022 |
| STEP-005 | Metrics, baselines, aggregation | done | reopened as 023 and 024 |
| STEP-006, 007 | Runner and integration | done | reopened as 024 and 026 |
| STEP-009 | Pilot | done | results discarded; repeated in 027 |
| STEP-010, 011 | Tuning and matrix size | in progress | results discarded; replaced by 028 and 029 |
| STEP-012 | Freeze | pending | replaced by 029 |
| STEP-013 to 015 | Official runs | pending | merged into 031 |
| STEP-016, 017 | Aggregation, guide, cleanup | pending | replaced by 030, 032 and 033 |
| STEP-018 | Independent audit | done | repeated in 026 |
