# Methods

How each model is trained, how its scores are obtained and how the metrics are computed. The conditions and the rules for choosing settings are in `docs/protocol.md`; values marked as defaults may be replaced by the exploratory selection.

## Input

Every model reads one text at a time, in training and in inference. Pairs only decide which texts share a batch and, for some objectives, which scores are compared. The text is the cleaned text of the corpus, lowercased only for `paradetox`. Apart from that, TF-IDF lowercases the words of every corpus, as in the pun detection reference, so traditional models do not see differences of capitalization. In `puntuguese` this hides the few puns marked only by a capital letter.

## Transformer classifier

- The representation is the last hidden state of the first token (`[CLS]`), followed by dropout and a linear layer with two outputs. The pooling layer of BERT is not used.
- The score is `s = logit_positive - logit_negative` and the probability is `sigmoid(s)`, which equals the softmax of the two logits. It is not calibrated further.
- The head starts from a normal distribution with the standard deviation of the encoder configuration and zero bias. It depends only on the seed, so all strategies start from the same weights.
- Texts are truncated to the maximum length of the corpus: 128 tokens for `puntuguese` and `paradetox`, 512 for `imdb_cad` and `fakebr`. Batches are padded to their longest text. Measured truncation is in `docs/corpora.md`.
- Weight decay is not applied to biases and normalization layers.
- Gradient accumulation is available and is 1 by default. With accumulation, ranking and contrastive terms would see only the texts of each partial batch.
- Deterministic PyTorch algorithms are required, and an operation without a deterministic version stops the run. A non-finite loss, gradient or validation logit also stops it.

## Objectives

`L = ce_weight * CE + relation_weight * R`. The weight of the cross-entropy is 1 in the planned conditions.

- `margin` and `logistic` compare the score of a positive text with the score of its partner in the batch.
- `contrastive` is the supervised contrastive loss (SupCon). For each text, the other texts of its class in the batch are attracted and all others are contrasted, on L2-normalized `[CLS]` states before dropout. It is averaged over the texts that have another text of the same class in the batch. Partner identity is not an input of this loss.

## Pair construction

- Every strategy uses each training text exactly once.
- `random` draws a permutation of the negatives and repairs the positions where both texts belong to one group. `random_dynamic` repeats this for each epoch with an independent random stream.
- `similarity` and `dissimilarity` solve a linear assignment that maximizes or minimizes the total cosine similarity, with pairs inside a group forbidden. The assignment is global: a text does not necessarily receive its nearest neighbour.
- Similarity comes from `intfloat/multilingual-e5-base` at a pinned revision, with the prefix `query: `, 512 tokens, mean pooling and L2 normalization. The encoder is not trained and sees training texts only.
- Pairs of reduced data are built inside the subset. A subset is made of whole groups.
- For each table, the similarity of partners, lexical overlap, length difference, share of nearest neighbours and overlap with the original pairs are recorded.

## Traditional models

All use word TF-IDF fitted on training texts only.

| Name | Estimator | Training examples |
|---|---|---|
| `tfidf_logreg` | logistic regression, L2 | texts |
| `tfidf_linear_svm` | linear SVM, squared hinge, L2 | texts |
| `tfidf_rbf_svm` | SVM with RBF kernel | texts |
| `tfidf_random_forest` | random forest | texts |
| `tfidf_ensemble` | mean probability of `tfidf_logreg`, `tfidf_rbf_svm` and `tfidf_random_forest` | texts |
| `pairwise_logreg` | logistic regression, L2 | differences between partners |
| `pairwise_linear_svm` | linear SVM, squared hinge, L2 | differences between partners |

A relational model is trained on `x_positive - x_negative` with target 1 and on the opposite vector with target -1. It has no intercept, because an intercept cancels out in a difference. The learned weights then score single texts. The individual and relational versions of a model share the solver, penalty, tolerance and iteration limit, and receive the same settings. Convergence is recorded for the final model, every calibration fold and the calibration itself.

### Calibration

One procedure serves the logistic regressions and the SVMs:

1. The training set is divided into five folds by `group_id`.
2. For each fold, TF-IDF and the model are fitted on the other four, and the fold is scored. Relational models build new pairs inside the four training folds.
3. A logistic function is fitted on these out-of-fold scores.
4. The final model is trained on all the training data. The function gives its probabilities.

No validation or test text is used. If the fitted slope is not positive, the standardized score is used instead and the record says so.

The forest probability is the mean of its trees and the ensemble probability is the mean of its members. Their score is the log-odds, with probabilities limited to the interval from 1e-6 to 1 - 1e-6.

### Decision

| Model | Natural threshold |
|---|---|
| Transformers | `s = 0`, equivalent to probability 0.5 |
| Individual linear models and RBF SVM | decision function equal to 0, with the intercept learned by the model |
| Relational linear models | calibrated probability 0.5: the score is the decision function minus the offset found by the calibration |
| Forest and ensemble | probability 0.5 |

Two consequences matter for reading the results:

- An individual SVM may assign a probability above 0.5 to a text that it classifies as negative, because its decision uses its own intercept and its probability comes from the calibration.
- A relational linear model has no intercept of its own, so its decisions depend on the calibration and those of the individual model do not. Differences in macro-F1 between the two therefore combine the effect of the training pairs and the origin of the threshold. ROC-AUC and Pairwise Accuracy do not depend on it, and the results with the threshold fitted on validation use one rule for both.

## Fitted threshold

The threshold that maximizes validation macro-F1 is searched over the midpoints between consecutive scores and one point beyond each end. Ties go to the value nearest zero. It is chosen once per trained model and used unchanged on the internal and external test sets.

## Metrics

| Metric | Definition |
|---|---|
| Macro-F1 | mean of the F1 of both classes |
| Balanced accuracy | mean recall of the classes present |
| MCC | Matthews correlation; 0 when undefined |
| ROC-AUC | from the scores; absent when one class is missing |
| Pairwise Accuracy | share of original pairs with `s_positive > s_negative`; ties count as errors |
| Pairwise Accuracy, half ties | the same with half a point per tie; complementary |
| Pair Exact Match | share of pairs with both texts classified correctly |
| Score Margin | `s_positive - s_negative` per pair: mean, median and standard deviation |
| Probability margin | the same with probabilities |
| Brier score | mean squared error of the probabilities |

Score margins are in the native scale of each model and can be compared only inside a model family. Probabilities are calibrated by the procedure above for the logistic regressions and SVMs only, so probability margins between families need the same caution.
