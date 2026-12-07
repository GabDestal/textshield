"""Baseline models: TF-IDF + Logistic Regression, and a BiLSTM with its own vocabulary.

Both are deliberately "no pretraining" baselines: the TF-IDF model has no notion of word
similarity, and the BiLSTM learns embeddings from scratch on the training split only. This is
the low end of the model-capacity/pretraining ablation.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from models.utils import BiLSTMConfig, LogRegConfig, TfidfConfig

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1

# Words (letters/digits/underscore, with inner apostrophes like "don't") or single punctuation.
_TOKEN_RE = re.compile(r"\w+(?:'\w+)*|[^\w\s]")


# --------------------------------------------------------------------------- TF-IDF + LogReg
def build_tfidf_logreg(tfidf: TfidfConfig, logreg: LogRegConfig, seed: int) -> Pipeline:
    """Build an (unfitted) TF-IDF -> LogisticRegression pipeline.

    A ``Pipeline`` keeps vectorizer and classifier together so the whole thing maps raw strings
    to probabilities -- exactly the interface TextAttack needs.

    Args:
        tfidf: Vectorizer settings.
        logreg: Classifier settings.
        seed: Random state for the solver.

    Returns:
        A scikit-learn pipeline with steps ``tfidf`` and ``clf``.
    """
    vectorizer = TfidfVectorizer(
        max_features=tfidf.max_features,
        ngram_range=(tfidf.ngram_min, tfidf.ngram_max),
        min_df=tfidf.min_df,
        sublinear_tf=tfidf.sublinear_tf,
        lowercase=tfidf.lowercase,
    )
    clf = LogisticRegression(C=logreg.C, max_iter=logreg.max_iter, random_state=seed)
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


# --------------------------------------------------------------------------- tokenizer + vocab
def simple_tokenize(text: str, lowercase: bool) -> list[str]:
    """Word-level regex tokenizer for the BiLSTM.

    Args:
        text: Raw text.
        lowercase: Lowercase first.

    Returns:
        List of word / punctuation tokens.
    """
    return _TOKEN_RE.findall(text.lower() if lowercase else text)


class Vocab:
    """Word <-> id mapping built from the training split only.

    Ids 0 and 1 are reserved for ``<pad>`` and ``<unk>``. Building from train only means
    words first seen at test time (including typos injected by attacks) map to ``<unk>``,
    which is a realistic property of this baseline and part of what Phase 3 measures.
    """

    def __init__(self, itos: Sequence[str], lowercase: bool) -> None:
        """Create a vocabulary from an id-ordered token list.

        Args:
            itos: Tokens indexed by id; must start with ``<pad>``, ``<unk>``.
            lowercase: Whether texts are lowercased before lookup.

        Raises:
            ValueError: If the special tokens are not at ids 0 and 1.
        """
        if list(itos[:2]) != [PAD_TOKEN, UNK_TOKEN]:
            raise ValueError("itos must start with <pad>, <unk>")
        self.itos = list(itos)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.lowercase = lowercase

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int, max_size: int, lowercase: bool) -> Vocab:
        """Count tokens and keep the most frequent ones.

        Ties in frequency are broken alphabetically so the vocabulary is deterministic.

        Args:
            texts: Training texts.
            min_freq: Minimum count to keep a token.
            max_size: Cap on vocabulary size, including the 2 special tokens.
            lowercase: Lowercase before counting.

        Returns:
            The vocabulary.
        """
        counts: Counter[str] = Counter()
        for t in texts:
            counts.update(simple_tokenize(t, lowercase))
        kept = sorted(
            (tok for tok, c in counts.items() if c >= min_freq), key=lambda t: (-counts[t], t)
        )
        return cls([PAD_TOKEN, UNK_TOKEN, *kept[: max(0, max_size - 2)]], lowercase)

    def __len__(self) -> int:
        """Vocabulary size including special tokens."""
        return len(self.itos)

    def encode(self, text: str, max_length: int) -> list[int]:
        """Tokenize, truncate and map to ids (at least one id, so LSTMs never see length 0).

        Args:
            text: Raw text.
            max_length: Maximum number of tokens kept.

        Returns:
            List of ids.
        """
        ids = [self.stoi.get(tok, UNK_ID) for tok in simple_tokenize(text, self.lowercase)]
        return ids[:max_length] or [UNK_ID]

    def save(self, path: str | Path) -> None:
        """Write the vocabulary as JSON.

        Args:
            path: Output file.
        """
        Path(path).write_text(
            json.dumps({"itos": self.itos, "lowercase": self.lowercase}), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> Vocab:
        """Read a vocabulary written by :meth:`save`.

        Args:
            path: JSON file.

        Returns:
            The vocabulary.
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["itos"], data["lowercase"])


def pad_batch(batch_ids: Sequence[Sequence[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad id sequences into a tensor.

    Args:
        batch_ids: Variable-length id lists.

    Returns:
        ``(input_ids [B, T], lengths [B])``.
    """
    lengths = torch.tensor([len(x) for x in batch_ids], dtype=torch.long)
    out = torch.full((len(batch_ids), int(lengths.max())), PAD_ID, dtype=torch.long)
    for i, ids in enumerate(batch_ids):
        out[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out, lengths


# --------------------------------------------------------------------------- BiLSTM
class BiLSTMClassifier(nn.Module):
    """Embedding -> (Bi)LSTM -> concat final forward/backward states -> dropout -> linear.

    Sequences are packed so padding never enters the recurrence; the final hidden state of each
    direction therefore summarises exactly the real tokens.
    """

    def __init__(self, vocab_size: int, num_labels: int, cfg: BiLSTMConfig) -> None:
        """Create the network.

        Args:
            vocab_size: Number of embeddings.
            num_labels: Number of output classes.
            cfg: Architecture settings.
        """
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, cfg.embedding_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(
            cfg.embedding_dim,
            cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(2 * cfg.hidden_dim, num_labels)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Compute logits.

        Args:
            input_ids: ``[B, T]`` padded ids.
            lengths: ``[B]`` true lengths (>= 1), on CPU or device.

        Returns:
            ``[B, num_labels]`` logits.
        """
        emb = self.dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        # h_n: [num_layers * 2, B, H]; last layer's forward and backward states.
        pooled = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        return self.head(self.dropout(pooled))
