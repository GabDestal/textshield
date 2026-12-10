"""Tests for src/demo.py and app.py (headless, with a tiny TF-IDF checkpoint)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from models.utils import (
    REPO_ROOT,
    checkpoint_sha256,
    load_attack_config,
    load_demo_config,
    load_raw_config,
)
from src.demo import (
    CHECKPOINT_ROOT_ENV,
    HUB_NON_CHECKPOINT_FILES,
    ChecksumError,
    InputError,
    checkpoint_dir,
    diff_html,
    hub_download_dir,
    model_info,
    predict_timed,
    prepare_text,
    resolve_checkpoint,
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
    for side in ("clean", "defended"):
        raw[side].pop("hub", None)  # no network in tests unless a test adds a fake hub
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


# --------------------------------------------------------------------------- Hub checkpoints
FAKE_REV = "a" * 40


def _with_hub(tmp_path: Path, sha: str) -> Path:
    path = _demo_yaml(tmp_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    for side in ("clean", "defended"):
        raw[side]["hub"] = {"repo_id": "user/tiny", "revision": FAKE_REV, "sha256": sha}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _fake_snapshot(src: Path, calls: list[dict]):  # noqa: ANN202
    def download(**kwargs: object) -> str:
        calls.append(kwargs)
        dest = Path(str(kwargs["local_dir"]))
        shutil.copytree(src, dest, dirs_exist_ok=True)
        (dest / "README.md").write_text("model card", encoding="utf-8")  # not hashed
        meta = dest / ".cache" / "huggingface"  # snapshot_download(local_dir=...) metadata
        meta.mkdir(parents=True, exist_ok=True)
        (meta / "model.safetensors.metadata").write_text("etag", encoding="utf-8")
        return str(dest)

    return download


def test_resolve_checkpoint_local(ckpt_root: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(CHECKPOINT_ROOT_ENV, str(ckpt_root))
    local = ckpt_root / "clean_exp" / "42"
    cfg = load_demo_config(_demo_yaml(tmp_path))
    r = resolve_checkpoint(cfg, cfg.clean)
    assert (r.directory, r.source, r.verified) == (local, "local", None)
    cfg = load_demo_config(_with_hub(tmp_path, checkpoint_sha256(local)))
    assert resolve_checkpoint(cfg, cfg.clean).verified is True
    cfg = load_demo_config(_with_hub(tmp_path, "0" * 64))
    r = resolve_checkpoint(cfg, cfg.clean, download=lambda **k: pytest.fail("no download"))
    assert (r.source, r.verified) == ("local", False)  # a re-trained model is still usable


def test_resolve_checkpoint_downloads_and_verifies(
    ckpt_root: Path, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv(CHECKPOINT_ROOT_ENV, str(tmp_path / "empty"))
    src = ckpt_root / "clean_exp" / "42"
    calls: list[dict] = []
    fake = _fake_snapshot(src, calls)
    cache = tmp_path / "hf"
    cfg = load_demo_config(_with_hub(tmp_path, checkpoint_sha256(src)))
    r = resolve_checkpoint(cfg, cfg.clean, download=fake, cache_root=cache)
    assert (r.source, r.verified) == ("hub", True)
    assert r.directory == hub_download_dir(cfg.clean.hub, cache)
    assert calls[0]["revision"] == FAKE_REV and calls[0]["repo_id"] == "user/tiny"
    assert calls[0]["local_dir"] == str(r.directory)  # plain copies, no symlinks
    assert set(calls[0]["ignore_patterns"]) == set(HUB_NON_CHECKPOINT_FILES)
    assert (r.directory / "meta.json").exists()

    def offline(**kwargs: object) -> str:
        raise AssertionError("a verified copy must not be downloaded again")

    again = resolve_checkpoint(cfg, cfg.clean, download=offline, cache_root=cache)
    assert (again.directory, again.verified) == (r.directory, True)

    bad = load_demo_config(_with_hub(tmp_path, "0" * 64))
    with pytest.raises(ChecksumError, match="refusing"):
        resolve_checkpoint(bad, bad.clean, download=fake, cache_root=cache)
    cfg = load_demo_config(_demo_yaml(tmp_path))  # no hub entry, no local checkpoint
    assert resolve_checkpoint(cfg, cfg.clean).source == "missing"


@pytest.mark.parametrize(
    ("field", "value"),
    [("revision", "main"), ("sha256", "abc"), ("repo_id", "no-user")],
)
def test_demo_config_rejects_bad_hub(tmp_path: Path, field: str, value: str) -> None:
    raw = yaml.safe_load(_with_hub(tmp_path, "0" * 64).read_text(encoding="utf-8"))
    raw["clean"]["hub"][field] = value
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="hub"):
        load_demo_config(p)


def test_repo_hub_hashes_match_attack_runs() -> None:
    # The pinned checksum must be the checkpoint every committed attack run was computed with.
    cfg = load_demo_config(DEMO_YAML)
    for model in (cfg.clean, cfg.defended):
        assert model.hub is not None, f"{model.experiment}: no hub entry"
        runs = sorted(
            (REPO_ROOT / "results" / "attacks" / model.experiment).glob(f"*/{model.seed}/run.json")
        )
        assert runs, model.experiment
        recorded = {json.loads(r.read_text(encoding="utf-8"))["checkpoint_sha256"] for r in runs}
        assert recorded == {model.hub.sha256}


def test_app_downloads_from_hub(
    ckpt_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub
    from huggingface_hub import constants

    src = ckpt_root / "clean_exp" / "42"
    calls: list[dict] = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot(src, calls))
    monkeypatch.setattr(constants, "HF_HOME", str(tmp_path / "hf"))  # not the real cache
    monkeypatch.setenv(CHECKPOINT_ROOT_ENV, str(tmp_path / "empty"))
    monkeypatch.setenv("TEXTSHIELD_DEMO_CONFIG", str(_with_hub(tmp_path, checkpoint_sha256(src))))
    at = _app().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert sum("sha256 verified" in c.value for c in at.caption) == 2
    at.text_area[0].set_value("a great and wonderful film").run()
    assert [m.value for m in at.metric] == ["positive", "positive"]
