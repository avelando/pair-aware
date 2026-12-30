# Corpora

Source revisions and raw checksums are pinned in `configs/corpora.yaml`. Source files live in `data/raw/<corpus>/`. Preparation writes `train.jsonl` and `validation.jsonl` under `data/development/<corpus>/` and `test.jsonl` under `data/evaluation/<corpus>/`. Each partition is written atomically in stable source order, with the positive member first. `data/manifests/<corpus>.json` records the SHA-256 of each partition, the source checksums, counts and exclusions. These directories are generated locally.

## Commands

```sh
podman compose run --rm cpu python -m pair_aware.data.prepare --corpus all
podman compose run --rm cpu python -m pair_aware.data.audit --corpus all
podman compose run --rm cpu python -m pair_aware.data.analysis --corpus all
podman compose run --rm cpu python -m pair_aware.data.representation --corpus puntuguese
podman compose run --rm cpu python -m pytest tests/test_data_*.py
```

A single corpus name is also accepted by preparation, audit and analysis. Preparing or auditing `imdb_contrast` requires prepared `imdb_cad` partitions. Preparation downloads missing source files and verifies their checksums. The Fake.br checksum covers the extracted text tree. Audit verifies existing files and records structural checks over all partitions at `data/audit/<corpus>.json`. Analysis and representation run with only development data mounted and write to `artifacts/diagnostics/analysis/` and `artifacts/diagnostics/representation/`. The representation CLI accepts repeated `--tokenizer NAME REVISION MAX_LENGTH` arguments and loads tokenizers from the local Hugging Face cache.

## Sources

| Corpus | Source and revision | Licence | Language | Pair type | Positive / negative |
|---|---|---|---|---|---|
| `puntuguese` | HF `Superar/Puntuguese`, `8166390b6d86535ad2d6fbe6f0fd59e9ebc82d14`, `pair_controlled` | CC-BY-SA-4.0 | pt (BR, PT) | counterfactual | pun / non_pun |
| `fakebr` | GitHub `roneysco/Fake.br-Corpus`, `780f5516c4ae070761632d98ac3368f3ded09d35`, `size_normalized_texts` | none stated | pt-BR | topic | fake / true |
| `faketruebr` | GitHub `jpchav98/FakeTrue.Br`, `37cdd5f2ac697a7cd3d678373f29a9d731a13e02` | none stated | pt-BR | topic | fake / true |
| `imdb_cad` | GitHub `acmi-lab/counterfactually-augmented-data`, `6f232a1d2a11462a30ce08fb4825b734ab30828e`, `sentiment/combined/paired` | Apache-2.0 | en | counterfactual | positive / negative |
| `imdb_contrast` | GitHub `allenai/contrast-sets`, `e2b87316ba7b30093bc9ffbc340e6550cab79f67`, `IMDb/data` test files | none stated | en | counterfactual | positive / negative |
| `paradetox` | HF `s-nlp/paradetox`, `958b799a4c3a7c16463632465aaaa8ad083235a8` | openrail++ (HF card); CC0-1.0 (GitHub `s-nlp/paradetox`, default branch) | en | parallel | toxic / neutral |

Direct links to the exact version of each source are in the README, section Corpora.

## Processing

Stored text uses Unicode NFC, replaces HTML line breaks with spaces, and collapses whitespace. Each corpus has two text comparisons.

- Model input is the cleaned text, lowercased only for `paradetox`. Identical members, contradictions and repeated inputs use this comparison. Lowercasing happens when a model consumes the text.
- The loose key casefolds text and joins word characters with spaces. It is used for groups, relatedness across pairs, and identifying repeated sources. Casing or punctuation can distinguish the two members even when their loose keys are equal.

Exclusions are applied in this order.

1. `empty_text` removes pairs with an empty cleaned member.
2. `identical_members` removes pairs with identical model inputs.
3. `contradictory_label` removes pairs when a member's model input occurs with both labels anywhere in the corpus. Pairs with identical members contribute a contradiction.
4. `extra_counterpart_of_source` retains the first eligible pair in source order for each loose source key, separately within each author partition. The source is the toxic text, true article, original pun or original review. `repeated_counterpart_text` checks both candidate members against previously retained model inputs. This keeps case or punctuation variants with distinct inputs while ensuring each input occurs at most once per partition. A loose-key match to an earlier counterpart alone is insufficient for deduplication.
5. `validation_duplicates_test` and `train_duplicates_heldout` remove whole development pairs with a loose-key match to a higher-priority author partition. Test has priority over validation, and validation over train.
6. `validation_near_duplicates_heldout` and `train_near_duplicates_heldout` remove development pairs linked to higher-priority partitions at cosine similarity of at least 0.9 on character 4–5-gram TF-IDF of the loose keys. Near duplicates are checked again after removals.

`puntuguese`, `imdb_cad` and `imdb_contrast` use author partitions. For the other corpora, groups are assigned to 70/10/20 partitions with seed 42. Group ordering uses a hash of the group texts.

A group is a connected component of pairs joined by any of three links between their texts:

- the same loose key;
- cosine similarity of at least 0.9 (near duplicate);
- a shared passage: word 5-gram containment of at least 0.5 and at least 10 distinct 5-grams in common.

The minimum of 10 keeps short formulaic texts apart, such as ParaDetox sentences that share one common phrase. In corpora with author partitions, links only join pairs of the same partition, so groups describe related pairs and the partitions stay as published. No random or similarity pair joins two members of one group.

## Counts

Each pair contains two examples, one per label. Zero-row development files are written for `imdb_contrast`.

| Corpus | Raw pairs | Kept before → after | Train before → after | Validation before → after | Test before → after |
|---|---:|---:|---:|---:|---:|
| `puntuguese` | 2,850 | 2,833 → 2,835 | 1,980 → 1,981 | 284 → 284 | 569 → 570 |
| `fakebr` | 3,600 | 3,599 → 3,599 | 2,521 → 2,529 | 359 → 357 | 719 → 713 |
| `faketruebr` | 1,791 | 1,391 → 1,395 | 971 → 998 | 140 → 133 | 280 → 264 |
| `imdb_cad` | 2,440 | 2,434 → 2,435 | 1,702 → 1,703 | 245 → 245 | 487 → 487 |
| `imdb_contrast` | 488 | 488 → 488 | 0 → 0 | 0 → 0 | 488 → 488 |
| `paradetox` | 19,744 | 11,748 → 11,782 | 8,220 → 8,248 | 1,177 → 1,177 | 2,351 → 2,357 |

| Corpus | Current exclusions in pairs |
|---|---|
| `puntuguese` | extra_counterpart_of_source 1, repeated_counterpart_text 7, train_duplicates_heldout 2, train_near_duplicates_heldout 4, validation_near_duplicates_heldout 1 |
| `fakebr` | extra_counterpart_of_source 1 |
| `faketruebr` | extra_counterpart_of_source 391, repeated_counterpart_text 5 |
| `imdb_cad` | identical_members 4, train_duplicates_heldout 1 |
| `imdb_contrast` | None |
| `paradetox` | identical_members 132, contradictory_label 45, extra_counterpart_of_source 7,754, repeated_counterpart_text 31 |

## Published counts

- `puntuguese`: the files match the pair-controlled partitions (1995 / 285 / 570 pairs). The repository README reports 4,903 puns (4,106 pt-BR, 797 pt-PT), which does not match the 2,850 pairs distributed; `data/puns.csv` has 2,909 rows and `data/puns.json` 2,850.
- `fakebr`: 3,600 aligned pairs, as published.
- `faketruebr`: 1,791 rows. A true article often serves several fake ones (1,403 distinct true texts, up to 12 uses).
- `imdb_cad`: 1,707 / 245 / 488 pairs, as published.
- `imdb_contrast`: 488 test pairs, as published. The 100 validation pairs are not distributed as separate files used here.
- `paradetox`: the card reports 19,766 paraphrases of 11,939 sentences; the file has 19,744 rows and 11,927 distinct toxic strings.

## Variety

`puntuguese` assigns variety by the source number in each ID. The authors’ dialect scripts at commit `136fe7b8f22f6de2884317e662d5694191f8e72b` assign source 4 to pt-PT and the others to pt-BR. There are 2,086 pt-BR pairs and 749 pt-PT pairs. Its token-level annotations are omitted from the prepared partitions. `fakebr` and `faketruebr` are marked pt-BR. English corpora have an empty variety field.

## IMDb Contrast overlap

The two source files are paired by line number and every pair flips the label. A pair is excluded if either member matches any IMDb CAD development text by loose key, cosine similarity at least 0.9, or shared-passage containment at least 0.5. Containment is the count of shared distinct word 5-grams of the loose keys divided by the smaller set's size. A text with fewer than five words has no 5-grams. The rules are counted independently, so a match can count under multiple rules. Similarity for this comparison uses only the contrast candidates and the IMDb CAD development texts in the TF-IDF fit.

Every rule found zero matches against development. Maximum cosine similarity was 0.4582 and maximum containment was 0.1064. Matches against IMDb CAD test are reported for each member role and are retained.

| IMDb Contrast member role | Loose key | Near duplicate | Shared passage | Any rule |
|---|---:|---:|---:|---:|
| Original | 486 | 487 | 487 | 487 |
| Edited | 0 | 156 | 404 | 404 |

The maximum observed cosine similarity and containment against IMDb CAD test were both 1. The manifest lists edited example IDs in `edited_example_ids` and the IDs of all contrast members meeting any test overlap rule in `reference_test_overlap_example_ids`.

## Shared passages across internal partitions

The counts are text pairs with containment of at least 0.5. The number in parentheses counts those with at least 10 shared 5-grams. The audit fails when a long passage crosses partitions in a corpus partitioned by this project.

| Corpus | Partitions | Train–validation | Train–test | Validation–test |
|---|---|---:|---:|---:|
| `imdb_cad` | authors | 0 (0) | 0 (0) | 0 (0) |
| `puntuguese` | authors | 26 (4) | 54 (0) | 7 (0) |
| `fakebr` | project | 1 (0) | 0 (0) | 0 (0) |
| `faketruebr` | project | 0 (0) | 0 (0) | 0 (0) |
| `paradetox` | project | 63 (0) | 212 (0) | 17 (0) |

- `fakebr`: an earlier split had 50 text pairs crossing partitions, with a median of 106 shared 5-grams, because the same article appears in several pairs. The passage link was added for this reason and moved those pairs into 75 groups with several pairs (largest: 5). The remaining case is one short headline quoted inside a longer article, between train and validation.
- `faketruebr`: the passage link raises the largest group from 3 to 51 pairs. The partition sizes follow whole groups and are 998, 133 and 264 pairs.
- `puntuguese`: 41 pairs share a question opening with a pair in another partition and have a different answer. The four long cases come from two questions repeated between train and validation. The author partitions are kept, so this is a known limitation of the corpus.
- `paradetox`: the links are short common phrases.

## Development text artefacts

ROC-AUC uses each property as a score. AUC below 0.5 indicates higher values in the negative class. Measurements combine train and validation. Surface statistics use the stored texts.

| Corpus | Observation |
|---|---|
| `puntuguese` | Surface AUCs range from 0.490 to 0.524. The median word count is 11 in both classes, and median word Jaccard similarity between partners is 0.778. |
| `fakebr` | Word count AUC is 0.494. Ending punctuation has AUC 0.801 and occurs in 66.8% of fake texts and 6.6% of true texts. Quotes and exclamation marks have AUCs of 0.666 and 0.631. The highest-frequency exclusive markers occur in 3.4% of fake texts and 4.4% of true texts. |
| `faketruebr` | Word count AUC is 0.094, with medians of 105 words for fake and 371 for true texts. Uppercase appears in 18.3% of true texts and in zero fake texts. Non-ASCII letters occur in 67.8% of fake texts and all true texts. The highest-frequency exclusive markers occur in 15.7% of fake texts and 25.8% of true texts. |
| `imdb_cad` | Surface AUCs range from 0.489 to 0.513. Median word Jaccard similarity between partners is 0.815. |
| `imdb_contrast` | The development partitions are empty. |
| `paradetox` | Uppercase occurs in 56.5% of neutral texts and in zero toxic texts. Word count AUC is 0.677, with medians of 12 words for toxic and 9 for neutral texts. The highest-frequency toxic-only marker occurs in 15.7% of toxic texts. |

Tokenizer diagnostics report truncation and collisions within each partition and across the combined development data. A collision between opposite labels counts every positive–negative combination with the same representation, including real partners. TF-IDF is fit on train and evaluated on both partitions with unigrams or unigrams plus bigrams, with and without corpus stop words, and with both vectorizer casing settings. The casing settings act on the model input, which is already lowercase for `paradetox`.

On Fake.br, 5.27%–14.21% of texts and 5.72%–14.93% of pairs were truncated at 512 tokens, depending on tokenizer. On IMDb CAD, at most 0.69% of texts and 0.87% of pairs were truncated at 512. BERT and multilingual BERT each mapped one IMDb CAD pair and four ParaDetox pairs to identical token IDs. ParaDetox and Puntuguese had zero truncation at 128 tokens. Puntuguese had 66–108 TF-IDF collisions, all between real partners. ParaDetox had 14–24 opposite-class TF-IDF collisions and up to 25 empty validation vectors. IMDb CAD had one to five TF-IDF collisions, all between real partners. Fake.br had zero tokenizer or TF-IDF collisions.

`paradetox`, `puntuguese` and the news corpora contain offensive or sensitive content.
