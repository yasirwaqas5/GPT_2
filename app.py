"""Mini GPT-2 — Streamlit demo application (Phase 3).

A professional, multi-page UI over the *existing* backend. All inference is
imported from :mod:`generate` / :mod:`sampling`; this file contains only UI and
presentation logic — no decoding is re-implemented here.

Run with::

    streamlit run app.py

Pages: Home · Generate · Training Metrics · Attention · Experiments · Architecture.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import streamlit as st
import torch

from config import EXPERIMENTS_DIR
from generate import compare_strategies, generate_text, save_comparison
from model import get_attention_maps, load_pretrained
from sampling import STRATEGIES, STRATEGY_LABELS
from tokenizer import BPETokenizer
from tracking import ExperimentDir, list_experiments

PAGES = ["Home", "Generate", "Training Metrics", "Attention", "Experiments", "Architecture"]

# Architectural highlights (Part 5). RoPE first — the project's modification.
ARCHITECTURE_HIGHLIGHTS = [
    ("RoPE (Rotary Positional Embeddings)",
     "The project's architectural modification beyond the original educational "
     "build. Instead of adding learned position vectors, RoPE rotates the query/key "
     "vectors by a position-dependent angle, encoding *relative* position directly "
     "in the attention dot-product. It generalizes better to longer contexts and is "
     "selectable alongside learned/sinusoidal encodings.", True),
    ("GPT-2 BPE Tokenizer",
     "Uses GPT-2's real byte-pair-encoding vocabulary (via tiktoken, 50,257 tokens) "
     "rather than a toy character tokenizer, so the model operates on realistic "
     "subword units.", False),
    ("Weight Tying",
     "The token-embedding matrix and the output projection share one weight tensor, "
     "cutting parameters and coupling input/output representations.", False),
    ("GELU Activation",
     "The feed-forward blocks use GELU (the GPT-2 default), a smooth activation that "
     "trains more stably than ReLU for transformers.", False),
    ("AdamW Optimizer",
     "Adam with decoupled weight decay — the standard, well-behaved optimizer for "
     "transformer language models.", False),
    ("Learning-Rate Warmup",
     "The LR ramps linearly over the first steps, avoiding the instability of a large "
     "learning rate on freshly initialized weights.", False),
    ("Cosine LR Scheduler",
     "After warmup the learning rate follows a cosine decay to a small floor, a "
     "schedule strongly associated with good final loss.", False),
    ("Gradient Clipping",
     "Gradient norms are clipped at 1.0 each step, preventing the occasional large "
     "update from destabilizing training.", False),
]


# --------------------------------------------------------------------------- #
# Cached backend resources
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_device_cached() -> str:
    """Cached device string for the session."""
    return "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource(show_spinner=False)
def get_tokenizer() -> BPETokenizer:
    """Cached BPE tokenizer (loaded once per session)."""
    return BPETokenizer()


@st.cache_resource(show_spinner=False)
def get_model(checkpoint_path: str):
    """Load (and cache) a model from a checkpoint path. Keyed by path string."""
    model, ckpt = load_pretrained(checkpoint_path, get_device_cached())
    return model, ckpt


def load_json(path: Path) -> Optional[dict]:
    """Load a JSON file, returning ``None`` if it does not exist."""
    if not Path(path).exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def sidebar() -> str:
    """Render the sidebar (navigation + device/experiment status); return the page."""
    st.sidebar.title("🧠 Mini GPT-2")
    st.sidebar.caption("Trained-from-scratch transformer")
    page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")

    st.sidebar.divider()
    device = get_device_cached()
    st.sidebar.markdown(f"**Device:** `{device}`")
    experiments = list_experiments(EXPERIMENTS_DIR)
    st.sidebar.markdown(f"**Experiments found:** {len(experiments)}")
    latest = experiments[0].name if experiments else "—"
    st.sidebar.markdown(f"**Latest:** `{latest}`")
    return page


def experiment_selector(key: str) -> Optional[ExperimentDir]:
    """Shared experiment picker; defaults to the most recent run."""
    experiments = list_experiments(EXPERIMENTS_DIR)
    if not experiments:
        st.warning("No experiments found yet. Run `python train.py` to create one.")
        return None
    names = [e.name for e in experiments]
    choice = st.selectbox("Experiment", names, index=0, key=key)
    return next(e for e in experiments if e.name == choice)


def checkpoint_selector(expdir: ExperimentDir, key: str) -> Optional[Path]:
    """Automatic checkpoint discovery within an experiment."""
    ckpts = expdir.available_checkpoints()
    if not ckpts:
        st.warning(f"No checkpoints in `{expdir.checkpoints}`.")
        return None
    labels = [p.name for p in ckpts]
    choice = st.selectbox("Checkpoint", labels, index=0, key=key)
    return next(p for p in ckpts if p.name == choice)


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_home() -> None:
    """Overview, architecture summary, and project highlights."""
    st.title("Mini GPT-2 — Trained From Scratch")
    st.markdown(
        "A decoder-only, GPT-2-style transformer implemented and trained from "
        "scratch — tokenization, self-attention, positional encoding and the full "
        "training loop — as an engineering study of transformer internals."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.subheader("Architecture")
            st.markdown(
                "- Decoder-only transformer\n"
                "- Pre-LayerNorm residual blocks\n"
                "- Multi-head causal self-attention\n"
                "- Weight-tied embedding / head"
            )
    with c2:
        with st.container(border=True):
            st.subheader("Tokenizer")
            st.markdown(
                "- GPT-2 BPE (`tiktoken`)\n"
                "- 50,257-token vocabulary\n"
                "- Char-level kept for ablation"
            )
    with c3:
        with st.container(border=True):
            st.subheader("Training")
            st.markdown(
                "- AdamW + weight decay\n"
                "- Warmup → cosine LR decay\n"
                "- Gradient clipping at 1.0\n"
                "- Full diagnostics tracked"
            )

    st.subheader("Project highlights")
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Positional encodings", "3", "learned · sinusoidal · RoPE")
    h2.metric("Sampling strategies", "4", "greedy · top-k · top-p · temp")
    h3.metric("Ablation studies", "4", "pos · act · tokenizer · scale")
    h4.metric("Diagnostics", "Level 2+", "grad · activations · attention")

    st.info("Head to **Generate** to sample text, or **Architecture** for the design highlights.")


def page_generate() -> None:
    """Interactive text generation and side-by-side strategy comparison."""
    st.title("Generate")
    expdir = experiment_selector("gen_exp")
    if expdir is None:
        return
    ckpt = checkpoint_selector(expdir, "gen_ckpt")
    if ckpt is None:
        return

    with st.container(border=True):
        prompt = st.text_area("Prompt", value="The future of AI is", height=90)
        col1, col2 = st.columns(2)
        strategy = col1.selectbox(
            "Sampling strategy", STRATEGIES, format_func=lambda s: STRATEGY_LABELS[s]
        )
        max_new_tokens = col2.slider("Maximum tokens", 10, 500, 150, step=10)

        s1, s2, s3 = st.columns(3)
        temperature = s1.slider("Temperature", 0.1, 2.0, 0.8, step=0.1)
        top_k = s2.slider("Top-K", 1, 200, 50, step=1)
        top_p = s3.slider("Top-P", 0.1, 1.0, 0.9, step=0.05)

        go = st.button("Generate", type="primary", use_container_width=True)

    if go:
        try:
            with st.spinner("Loading model…"):
                model, _ = get_model(str(ckpt))
                tokenizer = get_tokenizer()
            with st.spinner("Generating…"):
                text = generate_text(
                    model, tokenizer, prompt, get_device_cached(),
                    strategy=strategy, temperature=temperature,
                    top_k=top_k, top_p=top_p, max_new_tokens=max_new_tokens,
                )
            st.subheader("Generated text")
            st.write(text)
            st.download_button("Download text", text, file_name="generation.txt", mime="text/plain")
        except Exception as exc:  # noqa: BLE001 — surface any backend error to the UI
            st.error(f"Generation failed: {exc}")

    with st.expander("Compare all strategies on this prompt"):
        st.caption("Runs greedy, top-k, top-p and two temperatures side by side (seeded).")
        if st.button("Run comparison"):
            try:
                with st.spinner("Loading model…"):
                    model, _ = get_model(str(ckpt))
                    tokenizer = get_tokenizer()
                with st.spinner("Running strategies…"):
                    results = compare_strategies(
                        model, tokenizer, prompt, get_device_cached(), max_new_tokens=max_new_tokens
                    )
                    save_comparison(expdir, prompt, str(ckpt), results)
                st.table(
                    [
                        {
                            "Strategy": r["label"],
                            "Determinism": "deterministic" if r["deterministic"] else "stochastic",
                            "Output": " ".join(r["text"].split())[:120] + "…",
                        }
                        for r in results
                    ]
                )
                for r in results:
                    with st.expander(r["label"]):
                        st.write(r["text"])
                st.success(f"Saved comparison → {expdir.comparison_md}")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Comparison failed: {exc}")


def page_metrics() -> None:
    """Loss/validation curves, perplexity, gradient norms, and activation stats."""
    st.title("Training Metrics")
    expdir = experiment_selector("met_exp")
    if expdir is None:
        return
    metrics = load_json(expdir.metrics_json)
    summary = load_json(expdir.training_summary_json)
    if metrics is None:
        st.warning("No metrics.json for this experiment.")
        return

    history = metrics.get("history", [])
    if summary:
        final = summary.get("final", {})
        thr = summary.get("throughput", {})
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final val loss", f"{final.get('val_loss', float('nan')):.4f}")
        m2.metric("Perplexity", f"{final.get('perplexity', float('nan')):.2f}")
        m3.metric("Best val loss", f"{summary.get('best', {}).get('val_loss', float('nan')):.4f}")
        if thr:
            m4.metric("Throughput", f"{thr.get('tokens_per_sec', 0):,.0f} tok/s")

    if history:
        steps = [h[0] for h in history]
        st.subheader("Loss curves")
        st.line_chart(
            {"train": [h[1] for h in history], "val": [h[2] for h in history]},
            x=None,
        )
        st.caption(f"Iterations {steps[0]} – {steps[-1]}")

    with st.expander("Gradient norms", expanded=False):
        if expdir.gradient_norms_png.exists():
            st.image(str(expdir.gradient_norms_png))
        else:
            st.info("No gradient-norm plot for this run.")
    with st.expander("Activation statistics", expanded=False):
        if expdir.activation_statistics_png.exists():
            st.image(str(expdir.activation_statistics_png))
        else:
            st.info("No activation-statistics plot for this run.")
    with st.expander("Loss & LR curve (rendered)", expanded=False):
        if expdir.loss_curve_png.exists():
            st.image(str(expdir.loss_curve_png))


def page_attention() -> None:
    """Attention heatmaps with layer and head selectors."""
    st.title("Attention Visualization")
    expdir = experiment_selector("att_exp")
    if expdir is None:
        return
    ckpt = checkpoint_selector(expdir, "att_ckpt")
    if ckpt is None:
        return

    prompt = st.text_input("Prompt", value="To be, or not to")
    try:
        with st.spinner("Loading model…"):
            model, _ = get_model(str(ckpt))
            tokenizer = get_tokenizer()
        n_layers = len(model.blocks)
        col1, col2 = st.columns(2)
        layer = col1.slider("Layer", 0, n_layers - 1, 0)
        with st.spinner("Computing attention…"):
            att, ids = get_attention_maps(model, prompt, tokenizer, get_device_cached(), layer_idx=layer)
        n_heads = att.shape[0]
        head = col2.slider("Head", 0, n_heads - 1, 0)
        tokens = [tokenizer.decode([t]) for t in ids]

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(att[head].cpu().numpy(), cmap="viridis")
        ax.set_xticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=90, fontsize=8)
        ax.set_yticks(range(len(tokens)))
        ax.set_yticklabels(tokens, fontsize=8)
        ax.set_title(f"Layer {layer}, Head {head}")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Rows = query positions, columns = key positions. Brighter = more attention.")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Attention visualization failed: {exc}")


def page_experiments() -> None:
    """Browse experiment folders: config, plots, samples, and summary."""
    st.title("Experiments")
    expdir = experiment_selector("exp_exp")
    if expdir is None:
        return

    summary = load_json(expdir.training_summary_json)

    tab_cfg, tab_plots, tab_samples, tab_summary = st.tabs(
        ["Configuration", "Plots", "Samples", "Summary"]
    )

    with tab_cfg:
        if expdir.config_yaml.exists():
            st.code(expdir.config_yaml.read_text(encoding="utf-8"), language="yaml")
        else:
            st.info("No config.yaml.")

    with tab_plots:
        pngs = [
            ("Loss curve", expdir.loss_curve_png),
            ("Gradient norms", expdir.gradient_norms_png),
            ("Activation statistics", expdir.activation_statistics_png),
            ("Attention heatmap", expdir.attention_heatmap_png),
        ]
        shown = False
        for label, path in pngs:
            if path.exists():
                st.markdown(f"**{label}**")
                st.image(str(path))
                shown = True
        if not shown:
            st.info("No plots for this run.")

    with tab_samples:
        if expdir.generated_samples_txt.exists():
            st.text(expdir.generated_samples_txt.read_text(encoding="utf-8"))
        else:
            st.info("No generated samples.")
        if expdir.comparison_md.exists():
            with st.expander("Strategy comparison"):
                st.markdown(expdir.comparison_md.read_text(encoding="utf-8"))

    with tab_summary:
        if summary:
            st.json(summary)
        else:
            st.info("No training_summary.json.")


def page_architecture() -> None:
    """The 'Architectural Improvements' highlights (RoPE first)."""
    st.title("Architectural Improvements")
    st.markdown(
        "Design choices that take this beyond a minimal educational transformer. "
        "**RoPE** is the project's headline architectural modification."
    )
    for name, desc, is_rope in ARCHITECTURE_HIGHLIGHTS:
        with st.container(border=True):
            badge = "⭐ Project modification" if is_rope else "✔ Included"
            st.markdown(f"### {name}")
            st.caption(badge)
            st.write(desc)


PAGE_FUNCS = {
    "Home": page_home,
    "Generate": page_generate,
    "Training Metrics": page_metrics,
    "Attention": page_attention,
    "Experiments": page_experiments,
    "Architecture": page_architecture,
}


def main() -> None:
    """Configure the page and dispatch to the selected sidebar page."""
    st.set_page_config(
        page_title="Mini GPT-2",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    page = sidebar()
    PAGE_FUNCS[page]()


if __name__ == "__main__":
    main()
