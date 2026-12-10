"""Tests for src/demo.py and app.py (headless, with a tiny TF-IDF checkpoint)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from models.utils import REPO_ROOT, load_attack_config, load_demo_config, load_raw_config
from src.demo import (
    CHECKPOINT_ROOT_ENV,
    InputError,
    checkpoint_dir,
    diff_html,
    model_info,
    predict_timed,
    prepare_text,
    run_live_attack,
    word_diff,
)
from src.inference import SklearnTextClassifier, load_classifier

DEMO_YAML = REPO_ROOT / "configs" / "demo.yaml"
TEXTS = [
    "a great and wonderful film",
    "great acting , wonderful story",
    "a terrible and boring film",
    "terrible acting , boring story",
] * 3
LABELS = [1, 1, 0, 0] * 3


def _tiny_checkpoint(directory: Path) -> Path:
    pipe = make_pipeline(TfidfVectorizer(), LogisticRegression(C=100.0))
    pipe.fit(TEXTS, LABELS)
    SklearnTextClassifier(pipe, ["negative", "positive"]).save(directory)
    return directory


@pytest.fixture(scope="module")
def ckpt_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("ckpts")
    for exp in ("clean_exp", "defended_exp"):
        _tiny_checkpoint(root / exp / "42")
    return root


def _demo_yaml(tmp_path: Path, **overrides: object) -> Path:
    raw = load_raw_config(DEMO_YAML)
    raw["clean"] |= {"experiment": "clean_exp", "seed": 42}
    raw["defended"] |= {"experiment": "defended_exp", "seed": 42}
    raw["attacks"] = ["deepwordbug"]  # no downloads (TextFooler fetches embeddings + USE)
    raw["examples"] = ["a great and wonderful film"]
    raw |= overrides
    p = tmp_path / "demo.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return p


# --------------------------------------------------------------------------- config / input
def test_repo_demo_config_loads() -> None:
    cfg = load_demo_config(DEMO_YAML)
    suite = load_attack_config(REPO_ROOT / "configs" / "attacks.yaml")
    for name in cfg.attacks:
        assert suite.recipe(name).textattack_recipe is not None  # live attacks are TextAttack
    assert cfg.examples


def test_demo_config_rejects_too_long_example(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="example exceeds"):
        load_demo_config(_demo_yaml(tmp_path, max_words=3))


def test_prepare_text_cleans_like_training() -> None:
    assert prepare_text("  a  -LRB- fine -RRB-  film ", 10, 100) == "a ( fine ) film"


@pytest.mark.parametrize("text", ["", "   ", "<br />"])
def test_prepare_text_rejects_empty(text: str) -> None:
    with pytest.raises(InputError, match="Enter some text"):
        prepare_text(text, 10, 100)


def test_prepare_text_rejects_too_long() -> None:
    with pytest.raises(InputError, match="limit is 3"):
        prepare_text("one two three four", 3, 100)
    with pytest.raises(InputError, match="characters"):
        prepare_text("x" * 11, 10, 10)


def test_checkpoint_dir_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_demo_config(DEMO_YAML)
    monkeypatch.delenv(CHECKPOINT_ROOT_ENV, raising=False)
    assert checkpoint_dir(cfg, cfg.clean) == REPO_ROOT / "checkpoints" / "distilbert_sst2" / "42"
    monkeypatch.setenv(CHECKPOINT_ROOT_ENV, str(tmp_path))
    assert checkpoint_dir(cfg, cfg.defended) == tmp_path / "distilbert_sst2_at10" / "42"


# --------------------------------------------------------------------------- diff / model
def test_word_diff_marks_substitutions_and_insertions() -> None:
    left, right = word_diff("a great film .", "a grreat new film .")
    assert left == [("a", False), ("great", True), ("film", False), (".", False)]
    assert right == [("a", False), ("grreat", True), ("new", True), ("film", False), (".", False)]


def test_diff_html_escapes_user_text() -> None:
    out = diff_html([("<b>", True), ("&", False)], "hl")
    assert out == '<span class="hl">&lt;b&gt;</span> &amp;'


def test_predict_timed_and_model_info(ckpt_root: Path) -> None:
    d = ckpt_root / "clean_exp" / "42"
    clf = load_classifier(d)
    pred = predict_timed(clf, "a wonderful story")
    assert pred.label == "positive" and pred.label_id == 1
    assert pred.confidence == max(pred.probs.values())
    assert abs(sum(pred.probs.values()) - 1) < 1e-6 and pred.latency_ms >= 0
    info = model_info(clf, d)
    assert info.model_type == "tfidf_logreg" and info.size_mb > 0
    assert info.n_params is not None and info.n_params > 1


def test_run_live_attack_deepwordbug(ckpt_root: Path) -> None:
    from src.attacks import build_attack

    suite = load_attack_config(REPO_ROOT / "configs" / "attacks.yaml")
    clf = load_classifier(ckpt_root / "clean_exp" / "42")
    attack = build_attack(clf, suite.recipe("deepwordbug"), suite)
    text = "a great and wonderful film"
    out = run_live_attack(attack, "deepwordbug", clf, text, 42, suite)
    assert out.original_text == text and out.orig_label == "positive"
    assert out.result in {"successful", "failed"}
    assert (out.pert_label != out.orig_label) == (out.result == "successful")
    assert 0 < out.num_queries <= suite.query_budget
    again = run_live_attack(attack, "deepwordbug", clf, text, 42, suite)
    assert again.perturbed_text == out.perturbed_text  # seeded: reproducible


# --------------------------------------------------------------------------- app.py
@pytest.fixture
def app_env(ckpt_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(CHECKPOINT_ROOT_ENV, str(ckpt_root))
    cfg = _demo_yaml(tmp_path)
    monkeypatch.setenv("TEXTSHIELD_DEMO_CONFIG", str(cfg))
    return cfg


def _app():  # noqa: ANN202 (streamlit testing type)
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=120)


def test_app_predicts_and_attacks(app_env: Path) -> None:
    at = _app().run()
    assert not at.exception
    at.text_area[0].set_value("a great and wonderful film").run()
    assert [m.value for m in at.metric] == ["positive", "positive"]
    assert len(at.caption) and any("Inference time" in c.value for c in at.caption)
    at.button[0].click().run()
    assert not at.exception
    outcomes = [e.value for e in at.error] + [s.value for s in at.success]
    assert sum("Attack" in v for v in outcomes) == 2  # one outcome per model


def test_app_empty_input_warns(app_env: Path) -> None:
    at = _app().run()
    at.text_area[0].set_value("   ").run()
    assert not at.exception
    assert any("Enter some text" in w.value for w in at.warning)
    assert not at.metric


def test_app_missing_checkpoint(
    app_env: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(CHECKPOINT_ROOT_ENV, str(tmp_path / "nowhere"))
    at = _app().run()
    assert not at.exception
    assert sum("no checkpoint" in e.value for e in at.error) == 2
