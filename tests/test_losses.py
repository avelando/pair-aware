import math

import pytest
import torch

from pair_aware.losses import RelationalObjective, supervised_contrastive_loss

LOGITS = torch.tensor([[0.0, 2.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
LABELS = torch.tensor([1, 1, 0, 0])
EMBEDDINGS = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])


def softplus(value):
    return math.log1p(math.exp(value))


CE = (softplus(-2) + softplus(1) + softplus(-1) + softplus(1)) / 4


@pytest.mark.parametrize(
    "name, relation",
    [
        ("ce", 0.0),
        ("margin", 1.5),
        ("logistic", (softplus(-3) + softplus(2)) / 2),
        ("contrastive", math.log(math.e + 2) - 1),
    ],
)
def test_hand_computed_values(name, relation):
    objective = RelationalObjective(name, 1.0, 0.5, margin=1.0, temperature=1.0)
    output = objective(LOGITS, LABELS, EMBEDDINGS)
    assert output.ce.item() == pytest.approx(CE, abs=1e-6)
    assert output.relation.item() == pytest.approx(relation, abs=1e-6)
    assert output.total.item() == pytest.approx(CE + 0.5 * relation, abs=1e-6)


@pytest.mark.parametrize("name", ["margin", "logistic"])
def test_ranking_gradient_moves_scores_apart(name):
    logits = torch.zeros(4, 2, requires_grad=True)
    objective = RelationalObjective(name, ce_weight=0.0)
    objective(logits, LABELS, EMBEDDINGS).total.backward()
    score_gradient = logits.grad[:, 1] - logits.grad[:, 0]
    assert (score_gradient[:2] < 0).all()
    assert (score_gradient[2:] > 0).all()


@pytest.mark.parametrize("name", ["margin", "logistic"])
@pytest.mark.parametrize("labels", [[1, 0, 1, 0], [0, 0, 1, 1], [1, 1, 0], [1, 1, 1, 0]])
def test_pair_losses_validate_layout(name, labels):
    with pytest.raises(ValueError):
        RelationalObjective(name)(
            torch.zeros(len(labels), 2),
            torch.tensor(labels),
            torch.zeros(len(labels), 2),
        )


def test_contrastive_skips_anchors_without_positive():
    loss = supervised_contrastive_loss(EMBEDDINGS[1:], LABELS[1:], 1.0)
    assert loss.item() == pytest.approx(math.log(math.e + 1) - 1, abs=1e-6)


def test_contrastive_without_any_positive_is_zero_and_differentiable():
    embeddings = torch.randn(2, 4, requires_grad=True)
    loss = supervised_contrastive_loss(embeddings, torch.tensor([1, 0]), 0.1)
    loss.backward()
    assert loss.item() == 0.0
    assert torch.isfinite(embeddings.grad).all()


def test_contrastive_averages_over_several_positives():
    embeddings = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    loss = supervised_contrastive_loss(embeddings, torch.tensor([1, 1, 1]), 1.0)
    log_total = math.log(math.e + 1)
    first = log_total - 0.5
    third = math.log(2)
    assert loss.item() == pytest.approx((2 * first + third) / 3, abs=1e-6)


def test_contrastive_is_stable_and_float32_under_autocast():
    embeddings = torch.randn(8, 16, requires_grad=True)
    labels = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = supervised_contrastive_loss(embeddings, labels, 0.001)
    loss.backward()
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    assert torch.isfinite(embeddings.grad).all()


def test_contrastive_gradient_pulls_classes_apart():
    embeddings = torch.tensor([[1.0, 0.1], [0.1, 1.0], [1.0, 0.2], [0.2, 1.0]], requires_grad=True)
    before = supervised_contrastive_loss(embeddings, LABELS, 0.5)
    before.backward()
    moved = embeddings.detach() - 0.05 * embeddings.grad
    assert supervised_contrastive_loss(moved, LABELS, 0.5) < before


@pytest.mark.parametrize(
    "arguments",
    [
        {"name": "other"},
        {"name": "ce", "ce_weight": 0.0},
        {"name": "contrastive", "ce_weight": 0.0},
        {"name": "margin", "temperature": 0.0},
    ],
)
def test_invalid_objectives_are_rejected(arguments):
    with pytest.raises(ValueError):
        RelationalObjective(**arguments)


def reference_objective(name, logits, labels, embeddings, margin, temperature):
    scores = [positive - negative for negative, positive in logits]
    ce = sum(stable_softplus((1 - 2 * label) * score) for label, score in zip(labels, scores)) / len(labels)
    if name == "ce":
        return ce
    if name == "contrastive":
        norms = [math.sqrt(sum(value**2 for value in row)) for row in embeddings]
        normalized = [[value / norm for value in row] for row, norm in zip(embeddings, norms)]
        anchors = []
        for i, anchor in enumerate(normalized):
            values = {
                j: sum(x * y for x, y in zip(anchor, neighbor)) / temperature
                for j, neighbor in enumerate(normalized)
                if i != j
            }
            positive = [value for j, value in values.items() if labels[j] == labels[i]]
            if positive:
                largest = max(values.values())
                log_sum = largest + math.log(sum(math.exp(value - largest) for value in values.values()))
                anchors.append(log_sum - sum(positive) / len(positive))
        relation = sum(anchors) / len(anchors) if anchors else 0.0
    else:
        half = len(labels) // 2
        differences = [scores[i] - scores[i + half] for i in range(half)]
        penalties = [max(0, margin - d) if name == "margin" else stable_softplus(-d) for d in differences]
        relation = sum(penalties) / half
    return ce + 0.7 * relation


def stable_softplus(value):
    return max(0.0, value) + math.log1p(math.exp(-abs(value)))


@pytest.mark.parametrize("name", ["ce", "margin", "logistic", "contrastive"])
def test_float64_matches_independent_formula_and_finite_differences(name):
    logits = torch.tensor([[0.3, 0.7], [-0.2, 0.1], [0.1, -0.2], [0.4, 0.5]], dtype=torch.float64)
    embeddings = torch.tensor([[1.0, -0.2], [0.3, 0.8], [0.2, 0.6], [0.9, -0.4]], dtype=torch.float64)
    objective = RelationalObjective(name, relation_weight=0.7, margin=1.2, temperature=0.6)

    def reference(scores, vectors):
        return reference_objective(name, scores.tolist(), LABELS.tolist(), vectors.tolist(), 1.2, 0.6)

    output = objective(logits.requires_grad_(), LABELS, embeddings.requires_grad_()).total
    assert output.item() == pytest.approx(reference(logits, embeddings), abs=1e-12)
    output.backward()
    logits_data, embeddings_data = logits.detach(), embeddings.detach()
    for tensor, original, compute in [
        (logits, logits_data, lambda changed: reference(changed, embeddings_data)),
        (embeddings, embeddings_data, lambda changed: reference(logits_data, changed)),
    ]:
        for i, row in enumerate(original):
            for j, _ in enumerate(row):
                delta = torch.zeros_like(original)
                delta[i, j] = 1e-6
                finite_difference = (compute(original + delta) - compute(original - delta)) / 2e-6
                gradient = 0.0 if tensor.grad is None else tensor.grad[i, j].item()
                assert gradient == pytest.approx(finite_difference, abs=1e-8)


@pytest.mark.parametrize("name", ["ce", "margin", "logistic", "contrastive"])
def test_extreme_logits_and_one_example_per_class(name):
    logits = torch.tensor([[1000.0, -1000.0], [-1000.0, 1000.0]], dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([1, 0])
    embeddings = EMBEDDINGS[[0, 2]].double().requires_grad_()
    output = RelationalObjective(name, relation_weight=0.7)(logits, labels, embeddings)
    output.total.backward()
    expected = reference_objective(name, logits.tolist(), labels.tolist(), embeddings.tolist(), 1.0, 0.1)
    assert output.total.item() == pytest.approx(expected)
    assert torch.isfinite(logits.grad).all()
    if name == "contrastive":
        assert output.relation.item() == 0.0
        assert torch.count_nonzero(embeddings.grad) == 0


def test_supervised_contrastive_is_invariant_to_partner_reassignment():
    embeddings = torch.tensor(
        [[1.0, 0.2], [0.1, 1.0], [-1.0, 0.5], [-0.2, 1.0]], dtype=torch.float64, requires_grad=True
    )
    temperature = 0.6
    permutation = [0, 1, 3, 2]
    first = supervised_contrastive_loss(embeddings, LABELS, temperature)
    second = supervised_contrastive_loss(embeddings[permutation], LABELS, temperature)
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(torch.autograd.grad(first, embeddings)[0], torch.autograd.grad(second, embeddings)[0])


@pytest.mark.parametrize("temperature", [0.3, 1.0])
def test_opposite_contrast_set_compares_each_positive_only_with_the_other_class(temperature):
    generator = torch.Generator().manual_seed(3)
    embeddings = torch.randn(8, 5, generator=generator, dtype=torch.float64)
    labels = torch.tensor([1, 0, 1, 1, 0, 0, 1, 0])
    unit = embeddings / embeddings.norm(dim=1, keepdim=True)
    similarity = (unit @ unit.T / temperature).tolist()
    anchors = []
    for i, label in enumerate(labels.tolist()):
        others = [j for j in range(8) if j != i]
        negatives = sum(math.exp(similarity[i][j]) for j in others if labels[j] != label)
        terms = [
            math.log(math.exp(similarity[i][j]) + negatives) - similarity[i][j] for j in others if labels[j] == label
        ]
        anchors.append(sum(terms) / len(terms))
    loss = supervised_contrastive_loss(embeddings, labels, temperature, "opposite")
    assert loss.item() == pytest.approx(sum(anchors) / 8, abs=1e-10)
    assert loss < supervised_contrastive_loss(embeddings, labels, temperature)


def test_opposite_contrast_set_has_finite_gradients_with_a_single_class():
    embeddings = torch.randn(4, 3, requires_grad=True)
    supervised_contrastive_loss(embeddings, torch.ones(4, dtype=torch.long), 0.3, "opposite").backward()
    assert torch.isfinite(embeddings.grad).all()


def test_unknown_contrast_set_is_rejected():
    with pytest.raises(ValueError, match="contrast set"):
        RelationalObjective("contrastive", contrast_set="none")
