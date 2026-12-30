# E3: control strategies

Validation macro-F1 at the natural threshold, with the selected settings and seeds 7 and 11. Descriptive only: the official matrix was fixed before these runs, and no setting depends on them. All 40 runs finished and none collapsed to a single class.

| Corpus | Loss | Strategy | Mean | SD over seeds | Runs | Single-class runs | Seconds per run |
|---|---|---|---|---|---|---|---|
| `fakebr` | `ce` | `balanced` | 0.9944 | 0.0020 | 2 | 0 | 153 |
| `fakebr` | `ce` | `dissimilarity` | 0.9937 | 0.0010 | 2 | 0 | 154 |
| `fakebr` | `contrastive` | `balanced` | 0.9930 | 0.0020 | 2 | 0 | 154 |
| `fakebr` | `contrastive` | `dissimilarity` | 0.9937 | 0.0010 | 2 | 0 | 155 |
| `fakebr` | `margin` | `random_dynamic` | 0.9944 | 0.0020 | 2 | 0 | 154 |
| `imdb_cad` | `ce` | `balanced` | 0.9378 | 0.0043 | 2 | 0 | 83 |
| `imdb_cad` | `ce` | `dissimilarity` | 0.9388 | 0.0000 | 2 | 0 | 83 |
| `imdb_cad` | `contrastive` | `balanced` | 0.9429 | 0.0087 | 2 | 0 | 83 |
| `imdb_cad` | `contrastive` | `dissimilarity` | 0.9418 | 0.0072 | 2 | 0 | 83 |
| `imdb_cad` | `margin` | `random_dynamic` | 0.9449 | 0.0000 | 2 | 0 | 83 |
| `paradetox` | `ce` | `balanced` | 0.9807 | 0.0009 | 2 | 0 | 132 |
| `paradetox` | `ce` | `dissimilarity` | 0.9834 | 0.0006 | 2 | 0 | 132 |
| `paradetox` | `contrastive` | `balanced` | 0.9826 | 0.0018 | 2 | 0 | 134 |
| `paradetox` | `contrastive` | `dissimilarity` | 0.9815 | 0.0003 | 2 | 0 | 135 |
| `paradetox` | `margin` | `random_dynamic` | 0.9822 | 0.0006 | 2 | 0 | 132 |
| `puntuguese` | `ce` | `balanced` | 0.7699 | 0.0042 | 2 | 0 | 86 |
| `puntuguese` | `ce` | `dissimilarity` | 0.7722 | 0.0020 | 2 | 0 | 85 |
| `puntuguese` | `contrastive` | `balanced` | 0.7726 | 0.0028 | 2 | 0 | 86 |
| `puntuguese` | `contrastive` | `dissimilarity` | 0.7787 | 0.0084 | 2 | 0 | 86 |
| `puntuguese` | `margin` | `random_dynamic` | 0.7745 | 0.0073 | 2 | 0 | 86 |
