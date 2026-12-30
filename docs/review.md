# Technical and methodological review

Review of commit `e2cb3e3`, started on 2026-12-29 by the lead agent, after the revised brief. Every campaign run before this review was stopped and its results were deleted; none of them may be used to choose an official setting. The earlier audit is in `docs/code-audit.md`.

State of a finding: `open`, `fixed` (with the step that fixed it) or `kept` (reviewed, no change needed).

## Findings to correct

| Id | Component | Finding | Correction | Step | State |
|---|---|---|---|---|---|
| R-01 | Data | Members were compared by a key that ignores case and punctuation. It removed 2 valid `puntuguese` pairs, one of them a pun marked by capitalization, 1 `imdb_cad` pair and 22 `paradetox` pairs | Labels are contradictory only if the text given to the models is identical. The loose key is kept for grouping and leakage checks | 021 | fixed |
| R-02 | Data | The three partitions share one file, and exploratory code reads test rows before discarding them | One file per partition; the test file lives in another directory that exploratory containers do not mount | 021, 024 | fixed |
| R-03 | Data | Surface-signal analysis was computed on all partitions, including test | Integrity audit on all partitions; descriptive analysis on train and validation only | 021 | fixed |
| R-04 | Data | Overlap of `imdb_contrast` with `imdb_cad` development data is checked for exact text only; near duplicates are counted but not acted on | Objective exclusion rule for exact, near-duplicate and shared-passage matches; overlap with the internal test is reported, not excluded | 021 | fixed |
| R-05 | Pairing | The optimal assignment is recomputed by every run and full similarity matrices are stored | Content-addressed pair tables shared by reference; matrices are not stored | 022 | fixed |
| R-06 | Pairing | Only `similarity` pairs have diagnostics | Semantic, lexical and length diagnostics for every strategy, on training data | 022 | fixed |
| R-07 | Training | The contrastive objective is rejected for individual training, so its effect cannot be separated from batch organization | `individual` and `balanced` accept the contrastive objective | 022 | fixed |
| R-08 | Training | Paired batches are class-balanced and individual batches are not | `balanced` control: class-balanced batches without partners | 022 | fixed |
| R-09 | Training | Tokens processed and updates represented by the selected checkpoint are not recorded | Both are recorded | 022 | fixed |
| R-10 | Baselines | The individual SVM has an RBF kernel and the relational one is linear | Individual linear SVM with the same estimator, regularization and convergence settings; RBF kept as a complementary reference | 023 | fixed |
| R-11 | Baselines | Calibration differs: grouped cross-validation for the SVM with TF-IDF fitted outside the folds, in-sample scores for pairwise models. The offset of the pairwise models comes from the same in-sample scores, so it also moves their decisions; the earlier audit wrongly stated otherwise | One procedure for all margin classifiers: out-of-fold scores, folds by `group_id`, TF-IDF refitted in each fold, pairs rebuilt inside each fold | 023 | fixed |
| R-12 | Evaluation | The main Pairwise Accuracy gives half a point to ties | The strict version is the main definition; the other is complementary | 023 | fixed |
| R-13 | Evaluation | `imdb_contrast` originals repeat `imdb_cad` test texts, and metrics do not separate the new members | Instance metrics on the edited members are reported next to the full set | 023 | fixed |
| R-14 | Runner | A run counts as finished if a marker file exists | Checksums, configuration, prediction identities and recomputed metrics are checked; states `complete`, `pending`, `interrupted`, `incompatible`, `corrupted` | 024 | fixed |
| R-15 | Runner | No manifest of expected conditions; the lock stores only their number | Versioned manifest, required by the verification | 024 | fixed |
| R-16 | Runner | Official runs may start from any branch with a clean tree | Preflight requires `main`, equal to the published `origin/main` | 024 | fixed |
| R-17 | Runner | Training and validation ids and pair tables are not stored, only the hash of the pairs | Shared registry of id lists and pair tables, referenced by hash | 024 | fixed |
| R-18 | Runner | A copy of a deterministic fit counts as a run | Fits, reused fits and external evaluations are counted separately | 024 | fixed |
| R-19 | Runner | No heartbeat, campaign identifier or resource checks for RAM and disk | Campaign state file, heartbeat and resource guard | 024, 025 | fixed |
| R-20 | Tuning | Relation weights excluded `fakebr` and used BERTimbau base for `puntuguese`, whose official model was the large one | Every official corpus, architecture and loss is tuned in the new exploratory phase | 028 | fixed |
| R-21 | Representation | Truncation of pairs and identical representations of opposite classes were never measured | Diagnostics on train and validation, before the freeze | 021, 027 | fixed |
| R-22 | Data | Several `fakebr` pairs reuse the same article: 50 text pairs crossed our own partitions, with a median of 106 shared word 5-grams, undetected by the near-duplicate rule | Pairs that share a long passage form one group before the split, and the audit fails if one crosses partitions | 021 | fixed |

## Reviewed and kept

| Component | Check |
|---|---|
| Losses | Cross-entropy, margin, logistic and SupCon follow their definitions; the pair layout `[p1..pk, n1..nk]` is enforced; losses run in FP32 |
| `contrastive` | It is SupCon over the batch and does not use pair identities. Under a pair strategy only the composition of the batch changes |
| Partial batches | `n` pairs and `2n` texts give the same number and sizes of batches under every strategy |
| Fractions | Subsets are nested for a seed and drawn over groups |
| One-to-one matching | Random derangement across groups, and assignment maximizing total similarity with original partners and groups excluded |
| Training | Same initial weights, schedule and updates for a seed; best epoch by validation macro-F1; inference on single texts in FP32 |
| Seeds and determinism | Repeated GPU runs were identical |
