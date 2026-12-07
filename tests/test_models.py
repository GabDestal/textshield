"""Model-level tests: tokenizer/vocab, forward-pass shapes, TF-IDF pipeline, HF builder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from models.advanced import build_hf_classifier
from models.baseline import (
    PAD_ID,
    UNK_ID,
    BiLSTMClassifier,
    Vocab,
    build_tfidf_logreg,
    pad_batch,
    simple_tokenize,
)
from models.utils import BiLSTMConfig, LogRegConfig, TfidfConfig
from src.inference import BiLSTMTextClassifier, load_classifier

BILSTM_CFG = BiLSTMConfig(
    embedding_dim=8,
    hidden_dim=6,
    num_layers=2,
    dropout=0.1,
    min_freq=1,
    max_vocab_size=100,
    lowercase=True,
)


def test_simple_tokenize() -> None:
    assert simple_tokenize("It's NOT good!", lowercase=True) == ["it's", "not", "good", "!"]
    assert simple_tokenize("A  b", lowercase=False) == ["A", "b"]


def test_vocab_build_encode_roundtrip(tmp_path: Path) -> None:
    v = Vocab.build(["a a b", "a c", "d"], min_freq=2, max_size=10, lowercase=True)
    assert v.itos == ["<pad>", "<unk>", "a"]  # b, c, d below min_freq
    assert v.encode("a zzz", max_length=10) == [2, UNK_ID]
    assert v.encode("", max_length=10) == [UNK_ID]  # never empty
    assert len(v.encode("a " * 50, max_length=5)) == 5
    v.save(tmp_path / "v.json")
    assert Vocab.load(tmp_path / "v.json").itos == v.itos


def test_vocab_max_size_and_deterministic_ties() -> None:
    v = Vocab.build(["b a c"], min_freq=1, max_size=4, lowercase=True)
    assert v.itos == ["<pad>", "<unk>", "a", "b"]  # equal counts -> alphabetical


def test_pad_batch() -> None:
    ids, lengths = pad_batch([[5, 6, 7], [8]])
    assert ids.tolist() == [[5, 6, 7], [8, PAD_ID, PAD_ID]]
    assert lengths.tolist() == [3, 1]


def test_bilstm_forward_shape_and_padding_invariance() -> None:
    torch.manual_seed(0)
    model = BiLSTMClassifier(vocab_size=20, num_labels=4, cfg=BILSTM_CFG).eval()
    ids, lengths = pad_batch([[2, 3, 4], [5, 6], [7]])
    logits = model(ids, lengths)
    assert logits.shape == (3, 4)
    # Packing => extra padding must not change the output.
    padded = torch.cat([ids, torch.zeros(3, 5, dtype=torch.long)], dim=1)
    torch.testing.assert_close(model(padded, lengths), logits)


def test_bilstm_classifier_save_load(tmp_path: Path) -> None:
    vocab = Vocab.build(["good movie", "bad movie"], 1, 100, True)
    net = BiLSTMClassifier(len(vocab), 2, BILSTM_CFG)
    clf = BiLSTMTextClassifier(net, vocab, BILSTM_CFG, ["neg", "pos"], 16, 4, torch.device("cpu"))
    texts = ["good movie", "bad", "unknown words here", "movie"]
    p = clf.predict_proba(texts)
    assert p.shape == (4, 2)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-5)
    clf.save(tmp_path)
    np.testing.assert_allclose(load_classifier(tmp_path).predict_proba(texts), p, rtol=1e-5)


def test_predict_proba_preserves_order_with_length_sorting() -> None:
    vocab = Vocab.build(["a b c d e f"], 1, 100, True)
    net = BiLSTMClassifier(len(vocab), 2, BILSTM_CFG)
    clf = BiLSTMTextClassifier(net, vocab, BILSTM_CFG, ["n", "p"], 16, 2, torch.device("cpu"))
    texts = ["a b c d e f", "a", "c d", "b c d e"]
    batched = clf.predict_proba(texts)
    single = np.concatenate([clf.predict_proba([t]) for t in texts])
    np.testing.assert_allclose(batched, single, rtol=1e-5, atol=1e-6)


def test_predict_proba_restores_training_mode() -> None:
    vocab = Vocab.build(["a"], 1, 100, True)
    net = BiLSTMClassifier(len(vocab), 2, BILSTM_CFG).train()
    clf = BiLSTMTextClassifier(net, vocab, BILSTM_CFG, ["n", "p"], 16, 2, torch.device("cpu"))
    clf.predict_proba(["a"])
    assert net.training


def test_tfidf_logreg_fits(toy_splits: dict[str, pd.DataFrame]) -> None:
    pipe = build_tfidf_logreg(
        TfidfConfig(1000, 1, 2, 1, True, True), LogRegConfig(C=1.0, max_iter=200), seed=0
    )
    tr, te = toy_splits["train"], toy_splits["test"]
    pipe.fit(tr["text"], tr["label"])
    assert pipe.predict_proba(te["text"]).shape == (len(te), 2)
    assert (pipe.predict(te["text"]) == te["label"]).mean() > 0.9


def test_hf_builder_forward_shape(tiny_hf_dir: Path) -> None:
    model, tok = build_hf_classifier(str(tiny_hf_dir), ["a", "b", "c"], max_length=8)
    assert tok.model_max_length == 8
    assert model.config.id2label == {0: "a", 1: "b", 2: "c"}
    enc = tok(
        ["good movie", "the plot was really dull " * 5],
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    assert enc["input_ids"].shape[1] <= 8
    assert model(**enc).logits.shape == (2, 3)


@pytest.mark.parametrize("n", [0, 1])
def test_empty_and_single_inputs(n: int) -> None:
    vocab = Vocab.build(["a"], 1, 100, True)
    clf = BiLSTMTextClassifier(
        BiLSTMClassifier(len(vocab), 3, BILSTM_CFG),
        vocab,
        BILSTM_CFG,
        ["x", "y", "z"],
        16,
        2,
        torch.device("cpu"),
    )
    assert clf.predict_proba(["a"] * n).shape == (n, 3)
