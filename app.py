"""Streamlit demo: clean vs adversarially trained model, live attack with highlighted changes.

Run: ``streamlit run app.py``. Settings: ``configs/demo.yaml`` (or the file named by
``$TEXTSHIELD_DEMO_CONFIG``); checkpoints under ``checkpoints/`` (or
``$TEXTSHIELD_CHECKPOINT_ROOT``), else downloaded from the Hugging Face Hub at the pinned,
checksummed revision in the config. Logic lives in :mod:`src.demo`; this file is only layout.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import streamlit as st

from models.utils import (
    AttackSuiteConfig,
    DemoConfig,
    DemoModelConfig,
    load_attack_config,
    load_demo_config,
    resolve_path,
)
from src.demo import (
    AttackOutcome,
    InputError,
    ResolvedCheckpoint,
    checkpoint_dir,
    diff_html,
    model_info,
    predict_timed,
    prepare_text,
    resolve_checkpoint,
    run_live_attack,
    word_diff,
)
from src.inference import TextClassifier, load_classifier

DEMO_CONFIG_ENV = "TEXTSHIELD_DEMO_CONFIG"
CSS = """
<style>
.ts-removed { background: #fde2e1; color: #a1281f; text-decoration: line-through; }
.ts-added { background: #dcf5e3; color: #17643a; font-weight: 600; }
.ts-text { font-size: 1.05rem; line-height: 1.9; }
</style>
"""


def get_configs() -> tuple[DemoConfig, AttackSuiteConfig]:
    """Demo and attack settings (``$TEXTSHIELD_DEMO_CONFIG`` or ``configs/demo.yaml``)."""
    return load_configs(os.environ.get(DEMO_CONFIG_ENV) or "configs/demo.yaml")


@st.cache_resource(show_spinner="Loading configuration…")
def load_configs(path: str) -> tuple[DemoConfig, AttackSuiteConfig]:
    """Load the settings once per server process and config file (the path is the key)."""
    return load_demo_config(resolve_path(path)), load_attack_config(
        resolve_path("configs/attacks.yaml")
    )


@st.cache_resource(show_spinner="Loading model…")
def get_classifier(directory: str, device: str) -> TextClassifier:
    """Load a checkpoint once per server process."""
    return load_classifier(directory, device=device)


@st.cache_resource(show_spinner="Building attack (first time: downloads embeddings)…")
def get_attack(directory: str, device: str, recipe_name: str) -> Any:
    """Build one TextAttack recipe around one model, once per server process."""
    from src.attacks import build_attack, ensure_nltk_resources, keep_tensorflow_on_cpu

    _, suite = get_configs()
    keep_tensorflow_on_cpu()
    ensure_nltk_resources()
    return build_attack(get_classifier(directory, device), suite.recipe(recipe_name), suite)


@st.cache_resource(
    show_spinner="Fetching checkpoint (first run: ~256 MB from the Hugging Face Hub)…"
)
def get_checkpoint(cfg: DemoConfig, model: DemoModelConfig, local_dir: str) -> ResolvedCheckpoint:
    """Resolve (and if needed download and verify) one checkpoint, once per server process.

    ``local_dir`` is only part of the cache key: ``$TEXTSHIELD_CHECKPOINT_ROOT`` can change it.
    """
    return resolve_checkpoint(cfg, model)


def load_side(cfg: DemoConfig, model: DemoModelConfig) -> tuple[TextClassifier | None, Path]:
    """Load one demo model, or show why it is unavailable."""
    try:
        ckpt = get_checkpoint(cfg, model, str(checkpoint_dir(cfg, model)))
    except Exception as e:  # network down, checksum mismatch: say so, keep the app up
        st.error(f"**{model.name}**: could not get the checkpoint: {e}")
        return None, Path()
    directory = ckpt.directory
    if ckpt.source == "missing":
        st.error(
            f"**{model.name}**: no checkpoint at `{directory}` and no Hub entry in the demo "
            "config. Put the checkpoint there (see README, *Demo*)."
        )
        return None, directory
    if ckpt.source == "local" and ckpt.verified is False:
        st.warning(
            f"**{model.name}**: the local checkpoint differs from the published one the "
            "report's numbers come from (sha256 mismatch)."
        )
    try:
        return get_classifier(str(directory), cfg.device), directory
    except Exception as e:  # corrupt or incompatible checkpoint: say so, keep the app up
        st.error(f"**{model.name}**: could not load `{directory}`: {e}")
        return None, directory


def checkpoint_caption(cfg: DemoConfig, model: DemoModelConfig) -> str:
    """Where the loaded checkpoint came from, for the model header."""
    ckpt = get_checkpoint(cfg, model, str(checkpoint_dir(cfg, model)))
    if ckpt.source == "hub" and model.hub is not None:
        return f"from hf.co/{model.hub.repo_id} @ `{model.hub.revision[:7]}` · sha256 verified"
    if ckpt.verified:
        return "local checkpoint · sha256 matches the published one"
    return "local checkpoint"


def show_prediction(clf: TextClassifier, text: str) -> None:
    """Label, confidence bar and latency of one prediction."""
    pred = predict_timed(clf, text)
    st.metric(
        "Prediction", pred.label, f"{100 * pred.confidence:.1f}% confidence", delta_color="off"
    )
    for name, p in pred.probs.items():
        st.progress(p, text=f"{name}: {100 * p:.1f}%")
    st.caption(f"Inference time: {pred.latency_ms:.1f} ms")


def show_attack(out: AttackOutcome) -> None:
    """Outcome of one live attack, with the changed words highlighted."""
    before, after = word_diff(out.original_text, out.perturbed_text)
    if out.result == "successful":
        st.error(f"Attack succeeded: **{out.orig_label} → {out.pert_label}**")
    else:
        st.success(f"Attack failed: the prediction stayed **{out.orig_label}**")
    st.markdown("Original")
    st.markdown(
        f'<div class="ts-text">{diff_html(before, "ts-removed")}</div>', unsafe_allow_html=True
    )
    st.markdown("Adversarial" if out.result == "successful" else "Last attempt")
    st.markdown(
        f'<div class="ts-text">{diff_html(after, "ts-added")}</div>', unsafe_allow_html=True
    )
    st.caption(
        f"{out.orig_label} {100 * out.orig_conf:.1f}% → {out.pert_label} {100 * out.pert_conf:.1f}%"
        f" · {out.n_words_changed} word{'' if out.n_words_changed == 1 else 's'} changed"
        f" ({out.pct_words_perturbed:.0f}%)"
        f" · {out.num_queries}/{out.query_budget} queries · {out.time_s:.2f} s"
    )


def main() -> None:
    """Page layout."""
    st.set_page_config(page_title="TextShield", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("TextShield: adversarial robustness for sentiment classification")
    try:
        cfg, suite = get_configs()
    except Exception as e:
        st.error(f"Invalid demo configuration: {e}")
        st.stop()

    sides = [(m, *load_side(cfg, m)) for m in (cfg.clean, cfg.defended)]

    with st.sidebar:
        st.header("Models")
        for m, clf, directory in sides:
            st.subheader(m.name)
            if clf is None:
                st.caption("unavailable")
                continue
            info = model_info(clf, directory)
            params = f"{info.n_params / 1e6:.1f} M parameters · " if info.n_params else ""
            st.caption(f"`{m.experiment}` seed {m.seed} · {info.model_type}")
            st.caption(f"{params}{info.size_mb:.0f} MB on disk · {cfg.device}")
            st.caption(checkpoint_caption(cfg, m))
        st.header("Attack")
        attack_name = st.radio("Recipe", cfg.attacks, horizontal=True)
        st.caption(
            f"TextAttack recipe {suite.recipe(attack_name).textattack_recipe}, "
            f"query budget {suite.query_budget} (same as the robustness tables)."
        )

    example = st.selectbox("Example inputs", ["(type your own)", *cfg.examples])
    default = "" if example == "(type your own)" else example
    raw = st.text_area(
        f"Text (at most {cfg.max_words} words)", value=default, height=90, key=f"text::{default}"
    )
    try:
        text = prepare_text(raw, cfg.max_words, cfg.max_chars)
    except InputError as e:
        st.warning(str(e))
        st.stop()

    cols = st.columns(2)
    for col, (m, clf, _) in zip(cols, sides, strict=True):
        with col:
            st.subheader(m.name)
            if clf is not None:
                show_prediction(clf, text)

    if st.button(f"Attack both models with {attack_name}", type="primary"):
        for i, (col, (m, clf, directory)) in enumerate(zip(cols, sides, strict=True)):
            if clf is None:
                continue
            with col, st.spinner(f"Attacking {m.name}…"):
                try:
                    attack = get_attack(str(directory), cfg.device, attack_name)
                    out = run_live_attack(attack, attack_name, clf, text, cfg.seed, suite)
                except Exception as e:  # e.g. no internet for the first embedding download
                    st.error(f"Attack failed to run: {e}")
                    continue
                show_attack(out)
                other_m, other, _ = sides[1 - i]
                if out.result == "successful" and other is not None:
                    p = predict_timed(other, out.perturbed_text)
                    st.caption(
                        f"Transfer: {other_m.name} on this adversarial text → "
                        f"**{p.label}** ({100 * p.confidence:.1f}%)"
                    )


main()
