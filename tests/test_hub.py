"""Tests for src/hub.py: model cards from committed results, and the upload guard."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from models.utils import REPO_ROOT, HubModelConfig, checkpoint_sha256, load_hub_config
from src.hub import defense_rows, model_card, publish, recorded_sha256, robustness_rows

HUB = load_hub_config(REPO_ROOT / "configs" / "hub.yaml")


def test_hub_config_loads() -> None:
    assert [m.experiment for m in HUB.models] == ["distilbert_sst2", "distilbert_sst2_at10"]
    assert not HUB.private


def test_recorded_sha256_is_unique_per_model() -> None:
    a = recorded_sha256(REPO_ROOT, "distilbert_sst2", 42)
    b = recorded_sha256(REPO_ROOT, "distilbert_sst2_at10", 42)
    assert len(a) == len(b) == 64 and a != b
    with pytest.raises(ValueError):
        recorded_sha256(REPO_ROOT, "no_such_model", 42)


def test_cards_are_built_from_results() -> None:
    clean, at10 = (model_card(HUB, m) for m in HUB.models)
    for card, model in zip((clean, at10), HUB.models, strict=True):
        assert card.startswith("---\nlicense: apache-2.0\n")
        assert recorded_sha256(REPO_ROOT, model.experiment, model.seed) in card
        assert "| TextFooler (word) |" in card and "Valid ASR" in card
        assert HUB.github_url in card
    assert "Against the clean model" in at10 and "Against the clean model" not in clean
    rows = {r["Attack"]: r for r in robustness_rows(REPO_ROOT, "distilbert_sst2", 42)}
    assert rows["Back-translation (sentence)"]["Valid ASR"] == "—"
    assert float(rows["TextFooler (word)"]["Valid ASR"]) < float(rows["TextFooler (word)"]["ASR"])
    assert len(defense_rows(REPO_ROOT, "distilbert_sst2_at10")) == 5  # clean + 4 attacks


class _FakeApi:
    commits: list[dict] = []

    def whoami(self) -> dict:
        return {"name": "someone"}

    def create_repo(self, repo_id: str, **kwargs: object) -> None:
        self.repo = (repo_id, kwargs)

    def create_commit(self, repo_id: str, operations: list, commit_message: str):  # noqa: ANN201
        _FakeApi.commits.append({"repo_id": repo_id, "ops": operations})

        class Info:
            oid = "f" * 40

        return Info()


def _fake_repo(tmp_path: Path, model: HubModelConfig, sha: str) -> Path:
    root = tmp_path / "repo"
    for sub in ("configs", "results"):
        shutil.copytree(REPO_ROOT / sub, root / sub, dirs_exist_ok=True)
    shutil.copytree(
        REPO_ROOT / "data/processed/sst2/defenses/adversarial",
        root / "data/processed/sst2/defenses/adversarial",
    )
    ckpt = root / "checkpoints" / model.experiment / str(model.seed)
    ckpt.mkdir(parents=True)
    (ckpt / "model.safetensors").write_bytes(b"weights")
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    run = root / "results" / "attacks" / model.experiment
    for f in run.glob(f"*/{model.seed}/run.json"):
        f.write_text(
            f.read_text(encoding="utf-8").replace(
                recorded_sha256(REPO_ROOT, model.experiment, model.seed), sha
            ),
            encoding="utf-8",
        )
    return root


def test_publish_uploads_files_and_card_in_one_commit(tmp_path: Path, monkeypatch) -> None:
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeApi)
    model = HUB.models[0]
    root = _fake_repo(tmp_path, model, "0" * 64)
    ckpt = root / "checkpoints" / model.experiment / str(model.seed)
    with pytest.raises(ValueError, match="not uploading"):  # hash differs from the results
        publish(HUB, model, root)
    assert not _FakeApi.commits

    root = _fake_repo(tmp_path / "ok", model, checkpoint_sha256(ckpt))
    out = publish(HUB, model, root)
    assert out == {
        "repo_id": f"someone/{model.repo_name}",
        "revision": "f" * 40,
        "sha256": checkpoint_sha256(ckpt),
    }
    (commit,) = _FakeApi.commits
    paths = sorted(op.path_in_repo for op in commit["ops"])
    assert paths == ["README.md", "config.json", "model.safetensors"]
    card = next(op for op in commit["ops"] if op.path_in_repo == "README.md")
    assert b"someone/textshield-distilbert-sst2" in card.path_or_fileobj
