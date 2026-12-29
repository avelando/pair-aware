# Independent code audit

STEP-018, 2026-12-29, Codex GPT-6.2-Sol (medium), read-only, on commit `9050c31`. Decisions by the lead agent, before any pilot run.

## Fixed

| Finding | Change |
|---|---|
| Five near-duplicate links crossed the author partitions of `puntuguese` | The development pair of each link is removed; test is unchanged. The audit now fails on any near duplicate across partitions |
| Training, pairing and baseline functions accepted rows of other partitions | Each function requires `train` or `validation` rows and raises otherwise |
| Pairwise baselines accepted repeated pairs | Pairs must use every training text exactly once, as in neural training |
| A deterministic label could hide different outcomes with nearly equal scores | Identical metrics are also required |
| Similarity cache mixed injected and real encoders; shared temporary name | Injected encoders bypass the cache; temporary names are unique per process |
| Baselines depended slightly on training row order | Rows are sorted by `example_id` |
| A precision test could pass without checking inference precision | The test observes the encoder's output type |

## Not changed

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
