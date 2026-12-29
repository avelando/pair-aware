# Independent code audits

Two audits were made. The first one covers the version before the methodological revision; the second one covers the current code.

## First audit

STEP-018, 2026-12-29, Codex GPT-6.2-Sol (medium), read-only, on commit `9050c31`. Decisions by the lead agent, before any pilot run.

### Fixed

| Finding | Change |
|---|---|
| Five near-duplicate links crossed the author partitions of `puntuguese` | The development pair of each link is removed; test is unchanged. The audit now fails on any near duplicate across partitions |
| Training, pairing and baseline functions accepted rows of other partitions | Each function requires `train` or `validation` rows and raises otherwise |
| Pairwise baselines accepted repeated pairs | Pairs must use every training text exactly once, as in neural training |
| A deterministic label could hide different outcomes with nearly equal scores | Identical metrics are also required |
| Similarity cache mixed injected and real encoders; shared temporary name | Injected encoders bypass the cache; temporary names are unique per process |
| Baselines depended slightly on training row order | Rows are sorted by `example_id` |
| A precision test could pass without checking inference precision | The test observes the encoder's output type |

### Not changed

| Finding | Reason |
|---|---|
| Dropout masks depend on padding width | Batches contain different texts under each strategy, so masks cannot match across conditions. The effect is random and is covered by repeated seeds |
| TF-IDF is fitted before the SVM calibration folds | Affects only the SVM probabilities, uses training data only, and matches the reference ensemble |
| SVM score sign and calibrated probability can disagree | The decision rule is `score > 0`; probabilities serve only the ensemble and the probability margin |
| Exclusion order in cleaning | Applying the identical-member rule first would readmit 48 `paradetox` pairs whose text occurs with both labels. The documentation was corrected instead |
| First counterpart depends on raw row order | Raw files are pinned by checksum; the rule is documented |
| Fitted threshold does not consider 0 when it lies between two scores | The midpoint gives the same validation decisions |
| Pairwise baseline probabilities are calibrated on in-sample scores | Documented limitation; it affects only their probability margin, not their decisions |

The corpus-role decisions used signals computed on all partitions. The auditor reproduced the ones cited for `paradetox`, `fakebr` and `faketruebr` on development data alone.

Exploratory isolation depends on the runner and is checked in STEP-007.

One statement of this audit was wrong: the calibration of the pairwise models did affect their decisions. The revision corrected it (finding R-11 of `docs/review.md`).

## Second audit

STEP-026, 2026-12-29, Codex GPT-6.2-Sol (medium) with a fresh context, read-only, on commits `96ebc5c` and `e52e501`, before any exploratory campaign. Every finding was reproduced by running code.

| Finding | Decision |
|---|---|
| The verification of official results accepted validation predictions presented as test, and training ids equal to validation ids | Fixed. Corpora manifests record a signature of ids, pairs and labels of each partition. The frozen manifest carries it with the hashes of the training and validation ids. The runner and the verification compare them, and overlapping partitions are an error |
| Without the stored validation predictions, the fitted threshold was not checked | Fixed. Their absence is an error. `--skip-thresholds` accepts it explicitly, for copies of the repository without those files, and the report says so |
| An exploratory campaign could resume with pair tables different from those of its finished runs | Fixed. Finished runs are compared with the current tables and rejected as incompatible |
| The selection tool accepted runs outside the plan, and computed ties and grid edges after discarding settings | Fixed. It starts from the planned runs, rejects any other, and uses the planned grid |
| The README launched exploratory runs with the whole repository mounted | Fixed. It uses `tools/campaign.py`, which does not mount test data |
| Fractions were described over groups and computed over texts | The description was corrected. A target in texts keeps the number of updates equal between seeds |
| Dynamic padding changes dropout masks between strategies | Kept and described in `docs/protocol.md`. Different batches cannot share masks |
| TF-IDF lowercases every corpus | Kept and described in `docs/methods.md` |
| Deterministic models have one record instead of one per seed | Kept and described in `docs/protocol.md` |

Checked without defects: isolation of the development partitions, grouped calibration, initial weights, budget per strategy, the four losses, all metrics, epoch selection, optimality and exclusions of the pairings, nested fractions, external evaluation, and recovery after a forced kill.
