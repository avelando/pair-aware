# Methodological refinement

Review of the project on 2026-12-30 against the refinement request of the researcher, and the plan that follows from it. The official campaign, its lock, manifest and results are not changed. Statistical methods are in `docs/analysis-plan.md`.

## Review

State: **kept** (adequate as it is), **extend** (exists, needs a complement), **new**.

| Topic | What exists | State | What is missing |
|---|---|---|---|
| Matched seeds, subsets and partitions | same seeds, subsets, initial weights, batches and updates for every strategy; ids and hashes stored | kept | – |
| Statistical analysis | means and standard deviations over seeds | new | paired contrasts, intervals, effect sizes, multiplicity, equivalence |
| Surface diagnostics | 11 surface properties with ROC-AUC, exclusive markers, length, on development data | extend | digits, punctuation frequency, word length, special characters, tokens; models that combine them |
| Representation diagnostics | truncation and collisions of tokenizers and TF-IDF | extend | their relation to errors |
| Pair characterization | cosine, word overlap, character n-grams, length difference, share of nearest neighbours, for every strategy | extend | edit distance, share of edited words, values per pair, strata |
| `fakebr` artefacts | punctuation separates the classes (AUC 0.801); ceiling documented | extend | surface-only controls; training on neutralized text |
| `paradetox` artefacts | all models read lowercase text; length documented (AUC 0.677) | extend | strata by length and edit; surface-only controls |
| `puntuguese` repetition | shared question openings between partitions are counted | extend | sensitivity without the affected test pairs |
| `imdb_cad` edits | word overlap between partners | extend | size of edits and recurring edited words, in relation to errors |
| IMDb Contrast | all texts, edited texts, and texts outside the overlap | extend | original texts alone, pair metrics by subset, matching with `imdb_cad` |
| Other external sets | none | new | feasibility study before any adoption |
| Fractions | nested groups, nominal and effective values, updates and tokens recorded | kept | learning curves with intervals |
| Fixed number of updates | only the regime with fixed epochs | new | complementary regime |
| Ranking losses on reduced data | reduced data have `ce` and `contrastive` only | new | `contrastive` does not read partners, so the effect of explicit pairs on scarce data is untested |
| Error analysis | predictions of every run stored | new | agreement tables, strata, sampling of cases |
| Cost | time, tokens, padding, updates, memory per run | kept | – |

Two facts limit what can be done without training. Model weights are not stored, so a new evaluation set needs new training. Five seeds cannot give a p value below 0.0625 in a permutation or Wilcoxon test over seeds.

## Analyses without new training

They use stored predictions and take minutes of CPU.

| Id | Analysis | Priority |
|---|---|---|
| A1 | Families H0 to H5, secondary analyses, equivalence and sensitivity | 1 |
| A2 | Learning curves with intervals and area under the curve | 1 |
| A3 | Values per pair (similarity, overlap, edit distance, edited words, length) for original and artificial pairs, and performance by strata | 1 |
| A4 | IMDb Contrast by subset, and change from `imdb_cad` | 1 |
| A5 | Agreement between conditions: both correct, only one, none, and correct order with a wrong decision; stability over seeds | 1 |
| A6 | Surface-only controls: logistic regression, decision tree and random forest on surface features. Features and settings chosen on training and validation, one evaluation on test | 1 |
| A7 | Sensitivity on `puntuguese` without test pairs that share an opening with training, and errors in TF-IDF collisions | 2 |
| A8 | Recurring edited words on `imdb_cad` and `paradetox`, and their relation to errors | 2 |
| A9 | Sample of cases for reading: equal numbers per pattern of agreement and similarity band, drawn with a fixed seed. Published files have ids only; texts stay in `artifacts/` | 2 |

A property that predicts the label shows that a shortcut is available, not that a Transformer uses it. A performance drop after neutralization is stronger evidence, and still not proof of cause.

## Supplementary campaigns

Each has its own configuration, lock, manifest and output directory, `results/supplementary/<campaign>/`. None replaces an official result. Conditions are fixed here, before the confirmatory results are read, and apply to all corpora whatever those results are.

| Id | Question | Conditions | Fits | GPU | Priority |
|---|---|---|---:|---:|---|
| S1 | Do objectives that read the partner help when data are scarce? | `margin`, `logistic` × `random`, `real` × 10, 25, 50% × 4 corpora × 5 official seeds | 240 | 2.6 h | 1 |
| S2 | Does `fakebr` stay near the ceiling without surface cues? | `individual`, `balanced`, `random`, `real` with `ce` and `real` with `margin`, on neutralized text, 5 official seeds; traditional models on CPU | 25 | 1.1 h | 1 |
| S3 | Are the main contrasts stable with ten seeds? | `ce` and `contrastive` × `individual`, `balanced`, `random`, `similarity`, `real`; `margin`, `logistic` × `random`, `similarity`, `real`; 100%; 4 corpora; 5 new seeds | 320 | 10.3 h | 2 |
| S4 | How much of the effect of less data is an effect of fewer updates? | `individual`, `balanced`, `real` with `ce` and `real` with `margin` × 10, 25% × 4 corpora × 5 official seeds, with the updates of 100% | 160 | 5.1 h | 3 |

The researcher approved S1 to S4 on 2026-12-30, before the confirmatory results were read.

Total: 745 fits and about 19 hours of GPU, estimated from the measured training and overhead times of each corpus.

- **S1** takes only `random` and `real`, the contrast between arbitrary and original partners. Its controls are already in the official matrix.
- **S2** neutralizes capitalization, final punctuation, quotation marks and repeated punctuation, and nothing inside words or sentences. The exact rules are fixed on development data before training, with the same examples, partitions, seeds and settings. Punctuation may also be a legitimate sign of style, so original and neutralized results are shown together and neither is called the correct one.
- **S3** uses 103, 107, 109, 113 and 127, the five primes after 101, for every condition. The analysis with the five official seeds stays the confirmatory one; the ten seeds give shorter intervals and a smallest permutation p value of 0.002. The decision to run S3 does not depend on any result.
- **S4** keeps batch size, warmup share and linear schedule. The number of updates of the full training set means about 50 passes over the texts at 10% and 20 at 25%. Validation happens five times, at equal intervals of updates, as in the official runs. Overfitting is checked in the training and validation history. Equal updates do not mean equal cost: tokens, padding and time are recorded.

## External evaluation sets

Nothing is adopted yet. A set is accepted only if its source, licence and label definition are verified, its classes match those of the training corpus, and its overlap with training is measured with the rules of `docs/corpora.md`. It never takes part in a choice of model, setting or threshold. If a set is accepted before S3 starts, S3 also evaluates on it, at the cost of inference only.

| Task | Candidate | Known so far | To verify |
|---|---|---|---|
| Sentiment | Amazon, Yelp and Twitter reviews, used as out-of-domain tests by the authors of `imdb_cad` | same two classes, other domains | source, licence, sampling |
| Toxicity | Civil Comments | CC0; share of annotators per comment | limit for a binary label, sources shared with `paradetox` |
| Fake news | FakeRecogna | Brazilian Portuguese; MIT stated on its Hugging Face history; more real than fake texts | licence, label definition, overlap with `fakebr` |
| Fake news | `faketruebr`, already prepared | length separates the classes (AUC 0.094) | whether any subset is usable |
| Puns | none found | the earlier Portuguese humour corpus is reported to have leakage and a different definition | – |

## Order and criteria

1. **S1 and S2** after the official campaign is verified and published.
2. **A1 to A6** as soon as the official results are verified, with code tested on synthetic data with known answers beforehand.
3. **External sets:** decision before S3.
4. **S3**, then **S4**.

The refinement is complete when the 40 tests and the secondary analyses are published with their status of evidence; every supplementary run is verified against its manifest; every table can be regenerated by one documented command from stored predictions; the limits of each corpus are stated next to its results; and interpretation is written separately from the tables.

## Comparison between corpora

Language, task, relation between partners, architecture and size change together. Tables may show corpora side by side, but a difference between them is not attributed to one of these factors. A shared multilingual model would remove only the architecture from this list. mBERT was below the chosen model in every corpus in E1, so such an experiment is not planned.

| Corpus | Relation | What changes between partners |
|---|---|---|
| `puntuguese`, `imdb_cad` | counterfactual | a small edit that changes the label |
| `paradetox` | rewriting | the wording, while the content is kept as far as possible |
| `fakebr` | topic | the whole text; partners share only a subject |
