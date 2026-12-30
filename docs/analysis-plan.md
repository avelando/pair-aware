# Statistical analysis plan

Written on 2026-12-30, while the official campaign was running. At that moment the official Transformer runs on `imdb_cad`, `paradetox` and `imdb_contrast`, and every Transformer run on reduced data, had not been executed. The researcher asked for this plan on that day; until then inferential statistics were outside the scope of `docs/protocol.md`. The frozen protocol, its matrix, metrics and selection rules are unchanged: this plan only says how the stored predictions are compared.

## Status of the evidence

The plan was not written blind. This table is part of every report.

| Results | Known when the plan was written | Status of their analysis |
|---|---|---|
| Transformers on `imdb_cad`, `paradetox`, `imdb_contrast` (100%) | validation results of E1 to E3 only | confirmatory |
| Transformers on 10, 25 and 50% of the data, all corpora | none | confirmatory |
| Transformers on `puntuguese` (100%) | test means of all conditions, some values per seed | specified after observation |
| Transformers on `fakebr` (100%) | test means of the conditions finished by 14:30 | specified after observation |
| Traditional models, all corpora and fractions | test means of all conditions | specified after observation |

Analyses not listed here are labelled exploratory. Supplementary campaigns have their own status, stated in their protocol.

## Units and sources of variation

- **Training run.** A seed fixes head initialization, batch order, random partners and subset. Conditions with the same seed are matched. There are five independent repetitions per condition.
- **Evaluation unit.** Texts of one `group_id` are dependent, starting with the two members of a pair. The group is the unit of resampling. Test sets have 570, 702, 487, 2,349 and 488 groups for `puntuguese`, `fakebr`, `imdb_cad`, `paradetox` and `imdb_contrast`.
- Test examples, conditions and predictions of the same model are never counted as repetitions of the training.

## Estimate and interval

For a metric M and conditions A and B, `d_s = M(A, s) - M(B, s)` for each seed s, and the estimate is the mean of `d_s` over the S seeds.

- **Training variance:** `V_s = var(d_s) / S`.
- **Evaluation variance:** `V_g`, the variance of the mean difference over 2,000 bootstrap samples of groups. Each sample is applied jointly to all seeds and conditions.
- **Interval:** `d ± t(ν) * sqrt(V_s + V_g)`, with Satterthwaite degrees of freedom `ν = (V_s + V_g)² / (V_s² / (S - 1) + V_g² / (G - 1))`. The two-sided p value comes from the same statistic.
- Deterministic models have `V_s = 0`: their interval describes the evaluation set only, and the report says so.
- Contrasts that average several conditions are computed inside each seed first and then treated in the same way.

Every comparison reports the values of both conditions, `d`, `V_s` and `V_g` separately, the 95% interval, the relative change of the error `d / (1 - M(B))`, the paired standardized difference with small-sample correction, and the number of seeds with each sign. With five seeds the standardized difference is imprecise and is never interpreted alone.

### Why this method

Simulated coverage of nominal 95% intervals under no difference, with 500 groups and 4,000 repetitions per scenario:

| Interval | 5 seeds | 10 seeds |
|---|---|---|
| t interval over seeds only | 0.75 to 0.93 | 0.58 to 0.90 |
| Groups only | 0.88 to 0.95 | 0.91 to 0.95 |
| Both sources, this plan | 0.97 to 0.98 | 0.96 to 0.98 |
| Bootstrap of seeds and groups | 0.97 to 0.98 | 0.96 to 0.99 |

The ranges cover training noise larger than, similar to and smaller than evaluation noise. Ignoring either source gives intervals that are too short. The chosen interval is slightly conservative, because the interaction between seed and example enters both terms.

| Other method | Use |
|---|---|
| Wilcoxon signed-rank and sign-flip permutation over seeds | with five seeds the smallest two-sided p value is 0.0625, so they can never reach 0.05. The sign-flip value is reported for reference; Wilcoxon adds nothing to it |
| Permutation of conditions inside groups (10,000) | sensitivity analysis. It exchanges the predictions of both conditions for a whole group and all seeds, and is conditional on the trained models |
| McNemar on texts | not used as a test, because the two members of a pair are dependent. Discordant counts are reported per seed. The permutation by groups answers the same question under dependence |
| McNemar on pairs | descriptive, on Pair Exact Match, one seed at a time, in the corpora in which every group has one pair |
| Paired t test over seeds | not used alone: it ignores the evaluation set |

## Questions and families of hypotheses

Main metric: macro-F1 at the natural threshold, on the internal test set, one test per corpus. "Paired" is the mean of `random`, `similarity` and `real`. Unless stated, data are at 100%.

| Family | Contrast | Tests |
|---|---|---|
| H0 overall | mean of the paired conditions under `ce`, `margin`, `logistic` and `contrastive`, minus `individual`/`ce` | 4 |
| H1 batch balance | `balanced`/`ce` minus `individual`/`ce` | 4 |
| H2 partner in the batch | paired/`ce` minus `balanced`/`ce` | 4 |
| H3a original and random partners | `real` minus `random`, mean over the four losses | 4 |
| H3b original and similar partners | `real` minus `similarity`, mean over the four losses | 4 |
| H4 objective | `margin`, `logistic` and `contrastive`, each minus `ce`, mean over the paired strategies | 12 |
| H5 amount of data | (paired minus `individual`) at 10% minus the same difference at 100%, for `ce` and for `contrastive` | 8 |

Holm correction is applied inside each family, over all its corpora, at 0.05. Results are never pooled across corpora. A family answers one question; the reports show the raw and the adjusted p values and the total number of tests, 40.

**Secondary analyses**, with intervals and without claims based on p values:

- each strategy of H2 to H4 and each loss of H3 separately, including `dissimilarity` and `random_dynamic`;
- interactions as differences of differences: strategy and loss (`real` minus `random` under a ranking loss, minus the same under `ce`), and strategy and fraction at 25 and 50%;
- ROC-AUC, strict Pairwise Accuracy, Pair Exact Match and MCC, and macro-F1 with the threshold fitted on validation;
- learning curves and the area under the curve over the logarithm of the effective fraction, divided by its range;
- individual and relational linear models. Their decision thresholds have different origins, so ROC-AUC and the fitted threshold are read together with macro-F1;
- stability: spread over seeds and share of texts with the same prediction in all seeds.

## Equivalence

A difference that is not significant is reported as inconclusive. Equivalence is claimed only when the 90% interval lies inside `±Δ`, with Holm correction inside the family.

`Δ` is the smaller of 0.010 and 10% of the validation error (1 - macro-F1) of `individual`/`ce` in E1: a change below one point, or below a tenth of the errors, is not considered relevant in practice.

| Corpus | Validation macro-F1 in E1 | Δ |
|---|---|---|
| `puntuguese` | 0.7764 | 0.010 |
| `imdb_cad` | 0.9442 | 0.0056 |
| `paradetox` | 0.9820 | 0.0018 |
| `fakebr` | 0.9958 | not assessed: 10% of the error is less than one test text |

The researcher approved these margins on 2026-12-30, before the confirmatory results were read. They do not change from here on.

## Training that did not learn

A run is marked as not learning if its training cross-entropy in the last epoch is at least 0.658, that is 95% of ln 2, the value of a constant prediction. The criterion does not use the test set. It was written after two such runs were seen on `puntuguese` (`random_dynamic`/`margin` seed 42 and `real`/`contrastive` seed 73); the second still predicts both classes, so `single_class_runs` does not count it.

Main analyses keep every run. A sensitivity analysis removes the affected seeds from both conditions of a comparison. If the conclusion changes, both results are reported.

## Evaluation on IMDb Contrast

Results are given for all texts, original texts, edited texts, and texts with and without overlap with the `imdb_cad` test set. The original texts are almost all in that test set, so only the edited ones are new. The change from `imdb_cad` to the edited texts is reported in absolute and relative terms with intervals; groups are matched where both sets share the original review. It mixes generalization with differences in annotation and difficulty, and is not read as one or the other.

## Strata

Performance is described by bands of semantic similarity, lexical overlap, share of edited words and length difference between original partners. Limits are the quartiles of the original pairs in the training partition, so they do not depend on the test set. Associations with errors are observational; similarity, length and overlap vary together, and no effect is attributed to one of them.

## Reading of the results

Reports state the size of a difference and its interval before any p value, and keep four outcomes apart: evidence of a difference, evidence of equivalence, inconclusive, and contradictory between metrics or corpora. All 40 tests are published, whatever their result. Interpretation is a separate step, done by the researcher.
