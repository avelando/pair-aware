# Corpora

Configuration and raw checksums are in `configs/corpora.yaml`. Raw files are stored unmodified in `data/raw/<corpus>/`; processed files are `data/processed/<corpus>/examples.jsonl` and `manifest.json`; audit reports are `data/audit/<corpus>.json`. `data/` is not versioned.

## Commands

```
podman compose run --rm cpu python -m pair_aware.data.prepare --corpus all
podman compose run --rm cpu python -m pair_aware.data.audit --corpus all
podman compose run --rm cpu python -m pytest tests/test_data_*.py
```

`--corpus` also accepts one name. `imdb_contrast` requires a prepared `imdb_cad`. `prepare` downloads missing files from pinned revisions and verifies every checksum; the audit verifies them again. The `Fake.br` checksum covers the extracted text tree, not the downloaded archive.

## Sources

| Corpus | Source and revision | Licence | Language | Pair type | Positive / negative |
|---|---|---|---|---|---|
| `puntuguese` | HF `Superar/Puntuguese`, `8166390b6d86535ad2d6fbe6f0fd59e9ebc82d14`, `pair_controlled` | CC-BY-SA-4.0 | pt (BR, PT) | counterfactual | pun / non_pun |
| `fakebr` | GitHub `roneysco/Fake.br-Corpus`, `780f5516c4ae070761632d98ac3368f3ded09d35`, `size_normalized_texts` | none stated | pt-BR | topic | fake / true |
| `faketruebr` | GitHub `jpchav98/FakeTrue.Br`, `37cdd5f2ac697a7cd3d678373f29a9d731a13e02` | none stated | pt-BR | topic | fake / true |
| `imdb_cad` | GitHub `acmi-lab/counterfactually-augmented-data`, `6f232a1d2a11462a30ce08fb4825b734ab30828e`, `sentiment/combined/paired` | Apache-2.0 | en | counterfactual | positive / negative |
| `imdb_contrast` | GitHub `allenai/contrast-sets`, `e2b87316ba7b30093bc9ffbc340e6550cab79f67`, `IMDb/data` test files | none stated | en | counterfactual | positive / negative |
| `paradetox` | HF `s-nlp/paradetox`, `958b799a4c3a7c16463632465aaaa8ad083235a8` | openrail++ (HF card); CC0-1.0 (GitHub `s-nlp/paradetox`, default branch) | en | parallel | toxic / neutral |

## Processing

Text normalization is Unicode NFC, HTML line-break tags replaced by spaces and whitespace collapsed. No other change is made. Texts are compared by a normalized key: casefolded word characters separated by single spaces.

Pair exclusions are applied in this order:

1. `empty_text`.
2. `identical_members`: both members have the same key.
3. `contradictory_label`: a member key occurs with both labels anywhere in the corpus. Pairs with identical members count as evidence of a contradiction, although they are themselves excluded by rule 2.
4. `extra_counterpart_of_source`, `repeated_counterpart_text`: a key is used by one pair only (per author partition when there is one); the first pair in file order is kept. The source side is the toxic text, the true article, the original pun or the original review.
5. `validation_duplicates_test`, `train_duplicates_heldout`: author partitions only; test is never reduced by this rule.
6. `validation_near_duplicates_heldout`, `train_near_duplicates_heldout`: author partitions only; the development pair of a near-duplicate link that crosses partitions is removed, test before validation before train.

Split rule: author partitions for `puntuguese`, `imdb_cad` and `imdb_contrast` (all `test`). Otherwise 70/10/20 over groups, seed 42, ordered by a hash of the group texts, so assignment does not depend on row order. A group is a connected set of pairs linked by a shared key or by a near duplicate between members of different pairs (TF-IDF character 4-5-grams, cosine >= 0.9). For author partitions near duplicates do not change the partitions; rule 6 applies.

## Counts

Counts are pairs; each pair is one positive and one negative example.

| Corpus | Raw | Kept | Train | Validation | Test |
|---|---|---|---|---|---|
| `puntuguese` | 2850 | 2833 | 1980 | 284 | 569 |
| `fakebr` | 3600 | 3599 | 2521 | 359 | 719 |
| `faketruebr` | 1791 | 1391 | 971 | 140 | 280 |
| `imdb_cad` | 2440 | 2434 | 1702 | 245 | 487 |
| `imdb_contrast` | 488 | 488 | 0 | 0 | 488 |
| `paradetox` | 19744 | 11748 | 8220 | 1177 | 2351 |

| Corpus | Exclusions (pairs) |
|---|---|
| `puntuguese` | identical_members 2, extra_counterpart_of_source 1, repeated_counterpart_text 7, train_duplicates_heldout 2, train_near_duplicates_heldout 4, validation_near_duplicates_heldout 1 |
| `fakebr` | extra_counterpart_of_source 1 |
| `faketruebr` | extra_counterpart_of_source 387, repeated_counterpart_text 13 |
| `imdb_cad` | identical_members 5, train_duplicates_heldout 1 |
| `imdb_contrast` | none |
| `paradetox` | identical_members 151, contradictory_label 48, extra_counterpart_of_source 7731, repeated_counterpart_text 66 |

## Published counts

- `puntuguese`: the files match the pair-controlled partitions (1995 / 285 / 570 pairs). The repository README reports 4,903 puns (4,106 pt-BR, 797 pt-PT), which does not match the 2,850 pairs distributed; `data/puns.csv` has 2,909 rows and `data/puns.json` 2,850.
- `fakebr`: 3,600 aligned pairs, as published.
- `faketruebr`: 1,791 rows. A true article often serves several fake ones (1,403 distinct true texts, up to 12 uses).
- `imdb_cad`: 1,707 / 245 / 488 pairs, as published.
- `imdb_contrast`: 488 test pairs, as published. The 100 validation pairs are not distributed as separate files used here.
- `paradetox`: the card reports 19,766 paraphrases of 11,939 sentences; the file has 19,744 rows and 11,927 distinct toxic strings.

## Variety

`puntuguese` variety is assigned by source, not annotated per item. The first component of the ID is the source number (`data/README.md`), and the authors' dialect scripts at commit `136fe7b8f22f6de2884317e662d5694191f8e72b` treat source 4 as pt-PT and all others as pt-BR (`experiments/by_dialect/2-split_by_dialect.py`). Kept pairs: 2,084 pt-BR, 749 pt-PT. `fakebr` and `faketruebr` are marked pt-BR; English corpora have no variety.

Token-level annotations of `puntuguese` are not exported.

## `imdb_contrast` and `imdb_cad`

Contrast rows are paired by line number; every pair flips the label. No contrast-set text occurs in `imdb_cad` train or validation. 486 of the 488 original reviews are identical to `imdb_cad` test texts; none of the 488 edited reviews is. 156 edited reviews are near duplicates of an `imdb_cad` test text, 155 of them only of the pair sharing their original. The set is therefore not independent of `imdb_cad` test: only the edited members are new.

## Known artefacts

ROC-AUC values use one surface property of the text as the score; 0.5 means no signal and values below 0.5 favour the negative class.

| Corpus | Observation |
|---|---|
| `puntuguese` | No surface signal (AUC 0.49-0.53). The author partitions had 5 near-duplicate text pairs across partitions, 3 of them with different labels; rule 6 removes them. |
| `fakebr` | Length is balanced (AUC 0.49). Ending with punctuation has AUC 0.80 (66% fake, 6% true), consistent with truncation of the longer member. Quotes (0.67) and exclamation marks (0.63) also differ. One news-site name occurs only in fake texts (3.5%) and a newsletter formula only in true texts (4.5%). |
| `faketruebr` | Word count has AUC 0.09 (median 105 fake, 374 true). Fake texts contain no uppercase letter; 17% of true texts do. Accented letters appear in 70% of fake and all true texts. A fact-checking site footer occurs in about 13% of fake texts. Many true texts are fact-checking articles about the false claim: the word for "false" occurs in 54% of true and 3% of fake texts, a fact-check section label in 13% of true and no fake texts. |
| `imdb_cad` | No surface signal (AUC 0.49-0.51). |
| `imdb_contrast` | No surface signal (AUC 0.47-0.51). |
| `paradetox` | No toxic text contains an uppercase letter; 57% of neutral texts do (AUC of its presence 0.22). Toxic texts are longer (AUC 0.68). Profanity is largely exclusive to the toxic class, as expected from the task. |

A cased model can exploit the capitalization differences in `faketruebr` and `paradetox`. Texts are left unchanged.

`paradetox`, `puntuguese` and the news corpora contain offensive or sensitive content.
