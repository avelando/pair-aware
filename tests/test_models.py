import torch
from transformers import BertConfig, BertModel, BertTokenizer

from pair_aware.models import REVISIONS, load_classifier, load_tokenizer

VOCABULARY = {token: index for index, token in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "b"])}


def save_tiny(path):
    config = BertConfig(
        vocab_size=len(VOCABULARY),
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
    )
    BertModel(config).half().save_pretrained(path)
    BertTokenizer(vocab=VOCABULARY).save_pretrained(path)


def test_load_classifier_structure_and_precision(tmp_path):
    save_tiny(tmp_path)
    model = load_classifier(str(tmp_path), None).eval()
    tokenizer = load_tokenizer(str(tmp_path), None)
    assert model.encoder.pooler is None
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    output = model(**tokenizer(["a b", "b a"], return_tensors="pt"))
    assert output.logits.shape == (2, 2)
    assert output.embedding.shape == (2, 8)


def test_head_depends_only_on_the_seed(tmp_path):
    save_tiny(tmp_path)
    first = load_classifier(str(tmp_path), None)
    torch.rand(100)
    second = load_classifier(str(tmp_path), None)
    for model in (first, second):
        model.initialize_head(13)
    assert torch.equal(first.head.weight, second.head.weight)
    second.initialize_head(21)
    assert not torch.equal(first.head.weight, second.head.weight)


def test_registry_pins_full_commit_hashes():
    assert len(REVISIONS) == 5
    assert all(len(sha) == 40 for sha in REVISIONS.values())


def test_loaded_classifier_preserves_scores_and_embeddings_with_padding(tmp_path):
    save_tiny(tmp_path)
    model = load_classifier(str(tmp_path), None).eval()
    tokenizer = load_tokenizer(str(tmp_path), None)
    with torch.inference_mode():
        alone = model(**tokenizer("a", return_tensors="pt"))
        together = model(**tokenizer(["b a b", "a"], padding=True, return_tensors="pt"))
    torch.testing.assert_close(together.logits[1], alone.logits[0], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(together.embedding[1], alone.embedding[0], atol=1e-6, rtol=1e-6)
