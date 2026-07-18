"""Mini GPT-2 — Streamlit dashboard (Phase 3 UI, production design pass).

A professional, multi-page UI over the *existing* backend. All inference is
imported from :mod:`generate` / :mod:`sampling`; this file contains only UI and
presentation logic — no decoding is re-implemented here.

Run with::

    streamlit run app.py

Pages: Home · Generate · Training Metrics · Attention · Experiments · Architecture.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import streamlit as st
import torch
from matplotlib.colors import LinearSegmentedColormap

from config import EXPERIMENTS_DIR
from generate import compare_strategies, generate_text, save_comparison
from model import get_attention_maps, load_pretrained
from sampling import STRATEGIES, STRATEGY_LABELS
from tokenizer import BPETokenizer
from tracking import ExperimentDir, list_experiments

PAGES = ["Home", "Generate", "Training Metrics", "Attention", "Experiments", "Architecture"]

# Sage/forest palette-matched colormap for the attention heatmap.
_SAGE_CMAP = LinearSegmentedColormap.from_list(
    "sage", ["#F3F5F1", "#BAC8B1", "#7B9669", "#404E3B"]
)

# Architectural highlights (RoPE first — the project's modification).
ARCHITECTURE_HIGHLIGHTS = [
    ("RoPE (Rotary Positional Embeddings)",
     "The project's architectural modification beyond the original educational "
     "build. Instead of adding learned position vectors, RoPE rotates the query/key "
     "vectors by a position-dependent angle, encoding relative position directly "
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
# Design system (single, organized stylesheet)
# --------------------------------------------------------------------------- #
CSS = """
<style>
:root{
  --bg:#E6E6E6; --surface:#FFFFFF; --surface-2:#F4F5F1;
  --sage:#7B9669; --sage-strong:#6B855A; --forest:#404E3B;
  --slate:#6C8480; --light-sage:#BAC8B1;
  --border:#D4D9CD; --border-soft:#E1E5DC;
  --text:#43503E; --muted:#6E7B6B; --heading:#3A472F;
  --sidebar:#3B4736; --sidebar-2:#333E2F;
  --sidebar-text:#E7ECE1; --sidebar-muted:#A5B29C;
  --radius:14px; --radius-sm:10px;
  --shadow:0 1px 2px rgba(58,71,47,.05), 0 6px 20px rgba(58,71,47,.06);
  --shadow-sm:0 1px 2px rgba(58,71,47,.06);
  --font:-apple-system,BlinkMacSystemFont,"Segoe UI","Inter",Roboto,"Helvetica Neue",Arial,sans-serif;
}

/* ---- base & layout ---- */
html, body, [class*="css"], .stApp{ font-family:var(--font); color:var(--text); }
.stApp{ background:var(--bg); }
[data-testid="stHeader"]{ background:transparent; }
[data-testid="stDecoration"]{ display:none; }
footer{ display:none; }
.block-container{ max-width:1320px; padding:2.6rem 2.4rem 4rem; }
[data-testid="stSidebarCollapsedControl"]{
    display:flex !important;
    visibility:visible !important;
    opacity:1 !important;
    background:white;
    color:#404E3B !important;
    border-radius:8px;
    border:1px solid #D9D9D9;
}

/* ---- typography ---- */
h1,h2,h3,h4,h5{ color:var(--heading); font-weight:640; letter-spacing:-.01em; }
[data-testid="stMarkdownContainer"] p{ color:var(--text); line-height:1.62; }
a{ color:var(--sage-strong); }
[data-testid="stMarkdownContainer"] code{
  background:var(--surface-2); color:var(--forest); border:1px solid var(--border-soft);
  border-radius:6px; padding:.08em .4em; font-size:.85em;
}

.page-head{ margin:0 0 8px; }
.page-head h1{ font-size:1.85rem; font-weight:680; color:var(--forest); margin:0; }
.page-head p{ margin:9px 0 0; color:var(--muted); font-size:1.01rem; max-width:74ch; line-height:1.55; }
.rule{ height:1px; background:var(--border); margin:20px 0 26px; border:0; }
.section{ margin:30px 0 14px; }
.section h2{ font-size:1.05rem; font-weight:640; color:var(--forest); margin:0; }
.section p{ margin:4px 0 0; color:var(--muted); font-size:.88rem; }
.eyebrow{ font-size:.72rem; letter-spacing:.12em; text-transform:uppercase;
  color:var(--slate); font-weight:650; }

/* ---- KPI cards ---- */
.kpi-grid{ display:grid; grid-template-columns:repeat(auto-fit,minmax(185px,1fr));
  gap:16px; margin:6px 0 8px; }
.kpi{ background:var(--surface); border:1px solid var(--border); border-radius:var(--radius);
  padding:24px 28px; box-shadow:var(--shadow-sm); transition:box-shadow .18s, transform .18s; }
.kpi:hover{ box-shadow:var(--shadow); transform:translateY(-1px); }
.kpi-label{ font-size:.71rem; letter-spacing:.09em; text-transform:uppercase;
  color:var(--muted); font-weight:650; }
.kpi-value{ font-size:2.2rem; line-height:1.15; font-weight:660; color:var(--forest);
  margin-top:10px; font-variant-numeric:tabular-nums; }
.kpi-sub{ font-size:.79rem; color:var(--slate); margin-top:7px; }

/* ---- feature cards ---- */
.feature-grid{ display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:16px; }
.feature-card{ background:var(--surface); border:1px solid var(--border); border-radius:var(--radius);
  padding:24px 28px; box-shadow:var(--shadow-sm); }
.feature-card h4{ margin:0 0 14px; font-size:.74rem; letter-spacing:.09em; text-transform:uppercase;
  color:var(--sage-strong); font-weight:680; }
.feature-card ul{ margin:0; padding:0; list-style:none; }
.feature-card li{ position:relative; padding:5px 0 5px 18px; color:var(--text); font-size:.92rem; }
.feature-card li:before{ content:""; position:absolute; left:0; top:12px; width:6px; height:6px;
  border-radius:2px; background:var(--light-sage); }

/* ---- architecture cards ---- */
.arch-card{ background:var(--surface); border:1px solid var(--border); border-left:3px solid var(--border-soft);
  border-radius:var(--radius); padding:24px 28px; box-shadow:var(--shadow-sm); margin-bottom:14px; }
.arch-card.key{ border-left-color:var(--sage); }
.arch-head{ display:flex; align-items:center; justify-content:space-between; gap:14px; margin-bottom:9px; }
.arch-head h4{ margin:0; font-size:1.04rem; color:var(--forest); font-weight:640; }
.arch-card p{ margin:0; color:var(--text); line-height:1.62; font-size:.93rem; }
.badge{ font-size:.66rem; text-transform:uppercase; letter-spacing:.07em; font-weight:650;
  padding:4px 11px; border-radius:20px; background:var(--surface-2); color:var(--slate);
  border:1px solid var(--border); white-space:nowrap; }
.badge.key{ background:rgba(123,150,105,.13); color:var(--sage-strong); border-color:rgba(123,150,105,.32); }

/* ---- meta strip (experiments) ---- */
.meta-grid{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:1px;
  background:var(--border-soft); border:1px solid var(--border); border-radius:var(--radius);
  overflow:hidden; box-shadow:var(--shadow-sm); }
.meta-cell{ background:var(--surface); padding:15px 18px; }
.meta-cell .k{ font-size:.68rem; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); font-weight:650; }
.meta-cell .v{ font-size:1.02rem; color:var(--forest); font-weight:600; margin-top:6px;
  font-variant-numeric:tabular-nums; word-break:break-word; }

/* ---- generated output ---- */
.gen-output{ background:var(--surface); border:1px solid var(--border); border-radius:var(--radius);
  padding:20px 22px; min-height:230px; white-space:pre-wrap; line-height:1.65;
  color:var(--text); font-size:.95rem; box-shadow:var(--shadow-sm); }
.gen-empty{ background:var(--surface-2); border:1px dashed var(--border); border-radius:var(--radius);
  padding:40px 22px; min-height:230px; display:flex; align-items:center; justify-content:center;
  text-align:center; color:var(--muted); font-size:.92rem; }
.out-head{ display:flex; align-items:baseline; justify-content:space-between; margin-bottom:10px; }
.out-head .lbl{ font-size:.72rem; letter-spacing:.09em; text-transform:uppercase; color:var(--muted); font-weight:650; }
.out-head .cnt{ font-size:.76rem; color:var(--slate); }

/* ---- cards (keyed st.container panels) ----
   The outline + radius come from the native theme (borderColor / baseRadius);
   these add a white fill + soft shadow so panels read as raised cards. */
[class*="st-key-card"]{ background:var(--surface); box-shadow:var(--shadow-sm);
  border-radius:var(--radius); }
[class*="st-key-card"] > div{ padding:20px 22px; }

/* ---- buttons ---- */
.stButton > button, .stDownloadButton > button{
  border-radius:var(--radius-sm); font-weight:600; font-size:.9rem; padding:.55rem 1.1rem;
  border:1px solid var(--border); background:var(--surface); color:var(--forest);
  transition:all .15s ease; box-shadow:none; }
.stButton > button:hover, .stDownloadButton > button:hover{
  border-color:var(--sage); color:var(--sage-strong); background:var(--surface-2); }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"]{
  background:#404E3B; border-color:#404E3B; color:#fff; }
.stButton > button[kind="primary"]:hover{ background:#566850; border-color:#566850; color:#fff; }
.stDownloadButton > button{ background:var(--forest); border-color:var(--forest); color:#fff; }
.stDownloadButton > button:hover{ background:#4c5a45; border-color:#4c5a45; color:#fff; }

/* ---- inputs / select / textarea (border + radius come from the native theme) ---- */
.stTextArea textarea, .stTextInput input{ color:var(--text); font-size:.93rem; }
/* widget labels — scoped to main content so sidebar nav styling is untouched */
.block-container label, .block-container [data-testid="stWidgetLabel"] p{
  color:var(--muted) !important; font-size:.78rem !important; font-weight:600 !important;
  letter-spacing:.02em; }
/* slider thumb/track use the native primaryColor (sage) */
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"]{ color:var(--muted); }

/* ---- radio (used as inline options in main area) ---- */
[data-testid="stRadio"] label{ color:var(--text) !important; }

/* ---- tabs ---- */
[data-testid="stTabs"] [role="tablist"]{ gap:2px; border-bottom:1px solid var(--border); }
[data-testid="stTab"]{ color:var(--muted); font-weight:600; font-size:.9rem; }
[data-testid="stTab"][aria-selected="true"]{ color:var(--forest); }

/* ---- expanders ---- */
[data-testid="stExpander"]{ border:1px solid var(--border) !important; border-radius:var(--radius) !important;
  background:var(--surface); box-shadow:var(--shadow-sm); overflow:hidden; }
[data-testid="stExpander"] summary{ font-weight:600; color:var(--forest); font-size:.9rem; padding:14px 18px; }
[data-testid="stExpander"] summary:hover{ color:var(--sage-strong); }

/* ---- code ---- */
[data-testid="stCode"], pre{ border-radius:var(--radius) !important; border:1px solid var(--border) !important;
  background:var(--surface-2) !important; }
[data-testid="stCode"] code{ color:var(--forest); font-size:.85rem; }

/* ---- tables ---- */
[data-testid="stTable"] table{ border-collapse:separate; border-spacing:0; width:100%;
  border:1px solid var(--border); border-radius:var(--radius); overflow:hidden; background:var(--surface); }
[data-testid="stTable"] thead th{ background:var(--surface-2); color:var(--muted);
  font-size:.72rem; letter-spacing:.06em; text-transform:uppercase; font-weight:650;
  border-bottom:1px solid var(--border); padding:11px 14px; text-align:left; }
[data-testid="stTable"] tbody td{ color:var(--text); font-size:.88rem; padding:11px 14px;
  border-bottom:1px solid var(--border-soft); }
[data-testid="stTable"] tbody tr:last-child td{ border-bottom:0; }

/* ---- metrics (fallback) ---- */
[data-testid="stMetricValue"]{ color:var(--forest); font-variant-numeric:tabular-nums; }
[data-testid="stMetricLabel"]{ color:var(--muted); }

/* ---- alerts ---- */
[data-testid="stAlert"]{ border-radius:var(--radius); border:1px solid var(--border); }

/* ---- images ---- */
[data-testid="stImage"] img{ border-radius:var(--radius-sm); border:1px solid var(--border-soft); }

/* ---- file uploader (styled for consistency; no uploader is added) ---- */
[data-testid="stFileUploaderDropzone"]{ background:var(--surface-2); border:1px dashed var(--border);
  border-radius:var(--radius); }

/* ---- sidebar ---- */
[data-testid="stSidebar"]{ background:var(--sidebar); border-right:1px solid rgba(0,0,0,.08); }
[data-testid="stSidebar"] > div{ padding-top:1.1rem; }
[data-testid="stSidebar"] *{ color:var(--sidebar-text); }
.brand{ display:flex; align-items:center; gap:12px; padding:2px 6px 4px; }
.brand .mark{ width:38px; height:38px; border-radius:10px; background:linear-gradient(150deg,#89A377,#5F7650);
  display:flex; align-items:center; justify-content:center; color:#fff; font-weight:700;
  font-size:1rem; letter-spacing:.02em; box-shadow:0 2px 6px rgba(0,0,0,.25); flex:0 0 auto; }
.brand .wm{ line-height:1.1; }
.brand .wm .name{ font-size:1.02rem; font-weight:680; color:#fff; }
.brand .wm .sub{ font-size:.7rem; color:var(--sidebar-muted); letter-spacing:.06em; text-transform:uppercase; margin-top:2px; }
.nav-label{ font-size:.67rem; letter-spacing:.12em; text-transform:uppercase; color:var(--sidebar-muted);
  font-weight:650; padding:14px 8px 6px; }
[data-testid="stSidebar"] hr{ border-color:rgba(255,255,255,.08); margin:14px 0; }

/* ---------------- Sidebar Navigation ---------------- */

[data-testid="stSidebar"] [role="radiogroup"]{
    gap:4px;
}

[data-testid="stSidebar"] [role="radiogroup"] > label{
    display:flex;
    align-items:center;
    padding:10px 12px;
    margin:0;
    border-radius:10px;
    transition:all .15s ease;
    cursor:pointer;
}

/* Every piece of text inside the label */
[data-testid="stSidebar"] [role="radiogroup"] > label *{
    color:#E7ECE1 !important;
    font-size:.92rem !important;
    font-weight:550 !important;
}

/* Hover */

[data-testid="stSidebar"] [role="radiogroup"] > label:hover{
    background:rgba(255,255,255,.08);
}

/* Selected */

[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked){
    background:#7B9669;
    box-shadow:0 3px 10px rgba(0,0,0,.18);
}

[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) *{
    color:#FFFFFF !important;
    font-weight:650 !important;
}

/* Hide radio circles */

[data-testid="stSidebar"] input[type="radio"]{
    display:none;
}

/* sidebar status */
.status{ margin:6px 6px 0; padding:14px 15px; border-radius:var(--radius-sm);
  background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.08); }
.status .row{ display:flex; align-items:center; justify-content:space-between; padding:5px 0; }
.status .row .k{ font-size:.76rem; color:var(--sidebar-muted); }
.status .row .v{ font-size:.8rem; color:#fff; font-weight:600; }
.status .dot{ display:inline-block; width:7px; height:7px; border-radius:50%; background:#9CC182;
  margin-right:6px; vertical-align:middle; }
</style>
"""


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
# Reusable UI helpers (presentation only)
# --------------------------------------------------------------------------- #
def page_header(title: str, subtitle: str) -> None:
    """Consistent page title + subtitle + divider."""
    st.markdown(
        f'<div class="page-head"><h1>{html.escape(title)}</h1>'
        f'<p>{html.escape(subtitle)}</p></div><hr class="rule"/>',
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: Optional[str] = None) -> None:
    """A lightweight section header."""
    sub = f'<p>{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(f'<div class="section"><h2>{html.escape(title)}</h2>{sub}</div>',
                unsafe_allow_html=True)


def kpi_row(items: Sequence[Tuple[str, str, str]]) -> None:
    """Render a responsive row of KPI cards: (label, value, sub)."""
    cards = "".join(
        f'<div class="kpi"><div class="kpi-label">{html.escape(str(lbl))}</div>'
        f'<div class="kpi-value">{html.escape(str(val))}</div>'
        f'<div class="kpi-sub">{html.escape(str(sub))}</div></div>'
        for lbl, val, sub in items
    )
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


def feature_cards(cards: Sequence[Tuple[str, Sequence[str]]]) -> None:
    """Render a responsive grid of titled bullet-list feature cards."""
    blocks = []
    for title, items in cards:
        lis = "".join(f"<li>{html.escape(i)}</li>" for i in items)
        blocks.append(
            f'<div class="feature-card"><h4>{html.escape(title)}</h4><ul>{lis}</ul></div>'
        )
    st.markdown(f'<div class="feature-grid">{"".join(blocks)}</div>', unsafe_allow_html=True)


def meta_strip(cells: Sequence[Tuple[str, str]]) -> None:
    """Render a bordered metadata strip: (key, value)."""
    inner = "".join(
        f'<div class="meta-cell"><div class="k">{html.escape(str(k))}</div>'
        f'<div class="v">{html.escape(str(v))}</div></div>'
        for k, v in cells
    )
    st.markdown(f'<div class="meta-grid">{inner}</div>', unsafe_allow_html=True)


def loss_chart(history: list):
    """Build an on-brand Altair loss chart (falls back to None on any error)."""
    try:
        import altair as alt
        import pandas as pd

        rows = []
        for h in history:
            rows.append({"iteration": h[0], "loss": h[1], "series": "train"})
            rows.append({"iteration": h[0], "loss": h[2], "series": "val"})
        df = pd.DataFrame(rows)
        scale = alt.Scale(domain=["train", "val"], range=["#7B9669", "#6C8480"])
        base = alt.Chart(df)
        line = base.mark_line(strokeWidth=2.5, interpolate="monotone").encode(
            x=alt.X("iteration:Q", title="Iteration"),
            y=alt.Y("loss:Q", title="Loss", scale=alt.Scale(zero=False)),
            color=alt.Color("series:N", scale=scale,
                            legend=alt.Legend(title=None, orient="top-right")),
        )
        pts = base.mark_circle(size=32).encode(
            x="iteration:Q", y="loss:Q",
            color=alt.Color("series:N", scale=scale, legend=None),
        )
        return (line + pts).properties(height=300).configure_view(strokeWidth=0).configure_axis(
            labelColor="#6E7B6B", titleColor="#43503E", gridColor="#E1E5DC",
            domainColor="#D4D9CD", tickColor="#D4D9CD", labelFontSize=11, titleFontSize=12,
        ).configure_legend(labelColor="#43503E")
    except Exception:  # noqa: BLE001 — chart styling must never break the page
        return None


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def sidebar() -> str:
    """Render the sidebar (branding + navigation + status); return the page."""
    st.sidebar.markdown(
        '<div class="brand"><div class="mark">MG</div>'
        '<div class="wm"><div class="name">Mini GPT-2</div>'
        '<div class="sub">ML Platform</div></div></div>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown('<div class="nav-label">Workspace</div>', unsafe_allow_html=True)
    page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")

    device = get_device_cached()
    experiments = list_experiments(EXPERIMENTS_DIR)
    latest = experiments[0].name if experiments else "—"
    st.sidebar.markdown(
        f'<div class="status">'
        f'<div class="row"><span class="k">Runtime</span>'
        f'<span class="v"><span class="dot"></span>{html.escape(device)}</span></div>'
        f'<div class="row"><span class="k">Experiments</span>'
        f'<span class="v">{len(experiments)}</span></div>'
        f'<div class="row"><span class="k">Latest run</span>'
        f'<span class="v">{html.escape(latest)}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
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
    page_header(
        "Mini GPT-2",
        "A decoder-only, GPT-2-style transformer implemented and trained from scratch — "
        "tokenization, self-attention, positional encoding and the full training loop — "
        "presented as an engineering study of transformer internals.",
    )

    kpi_row([
        ("Positional encodings", "3", "learned · sinusoidal · RoPE"),
        ("Sampling strategies", "4", "greedy · top-k · top-p · temp"),
        ("Ablation studies", "4", "pos · act · tokenizer · scale"),
        ("Diagnostics", "Level 2+", "grad · activations · attention"),
    ])

    section("System overview", "The three pillars of the implementation.")
    feature_cards([
        ("Architecture", [
            "Decoder-only transformer",
            "Pre-LayerNorm residual blocks",
            "Multi-head causal self-attention",
            "Weight-tied embedding / head",
        ]),
        ("Tokenizer", [
            "GPT-2 BPE (tiktoken)",
            "50,257-token vocabulary",
            "Char-level kept for ablation",
        ]),
        ("Training", [
            "AdamW + weight decay",
            "Warmup → cosine LR decay",
            "Gradient clipping at 1.0",
            "Full diagnostics tracked",
        ]),
    ])

    st.markdown("")
    st.info("Open **Generate** to sample text, or **Architecture** for the design highlights.")


def page_generate() -> None:
    """Interactive text generation and side-by-side strategy comparison."""
    page_header(
        "Generate",
        "An enterprise LLM playground over your trained checkpoints — compose a prompt, "
        "tune sampling, and inspect the output.",
    )

    top = st.columns([1, 1, 2])
    with top[0]:
        expdir = experiment_selector("gen_exp")
    if expdir is None:
        return
    with top[1]:
        ckpt = checkpoint_selector(expdir, "gen_ckpt")
    if ckpt is None:
        return

    st.markdown('<div class="section"><h2>Playground</h2></div>', unsafe_allow_html=True)
    left, right = st.columns([1.25, 1], gap="large")

    with left:
        with st.container(border=True, key="card_gen_controls"):
            prompt = st.text_area("Prompt", value="To be, or not to", height=132)
            strategy = st.selectbox(
                "Sampling strategy", STRATEGIES, format_func=lambda s: STRATEGY_LABELS[s]
            )
            c1, c2 = st.columns(2)
            temperature = c1.slider("Temperature", 0.1, 2.0, 0.8, step=0.1)
            max_new_tokens = c2.slider("Maximum tokens", 10, 500, 150, step=10)
            c3, c4 = st.columns(2)
            top_k = c3.slider("Top-K", 1, 200, 50, step=1)
            top_p = c4.slider("Top-P", 0.1, 1.0, 0.9, step=0.05)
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
            st.session_state["gen_text"] = text
            st.session_state["gen_strategy"] = STRATEGY_LABELS[strategy]
        except Exception as exc:  # noqa: BLE001 — surface any backend error to the UI
            st.session_state.pop("gen_text", None)
            st.error(f"Generation failed: {exc}")

    with right:
        text = st.session_state.get("gen_text")
        if text:
            meta = st.session_state.get("gen_strategy", "")
            n_words = len(text.split())
            st.markdown(
                f'<div class="out-head"><span class="lbl">Output</span>'
                f'<span class="cnt">{meta} · {n_words} words</span></div>'
                f'<div class="gen-output">{html.escape(text)}</div>',
                unsafe_allow_html=True,
            )
            st.download_button(
                "Download text", text, file_name="generation.txt",
                mime="text/plain", use_container_width=True,
            )
        else:
            st.markdown(
                '<div class="out-head"><span class="lbl">Output</span></div>'
                '<div class="gen-empty">Your generated text will appear here.<br>'
                'Compose a prompt and press Generate.</div>',
                unsafe_allow_html=True,
            )

    section("Strategy comparison", "Run the same prompt through every decoding strategy.")
    with st.expander("Compare all strategies (greedy · top-k · top-p · two temperatures)"):
        st.caption("Seeded, so the comparison is reproducible.")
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
    page_header(
        "Training Metrics",
        "Analytics for a completed training run — convergence, throughput, and "
        "diagnostic signals.",
    )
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
        best = summary.get("best", {})
        kpi_row([
            ("Final val loss", f"{final.get('val_loss', float('nan')):.4f}", "cross-entropy"),
            ("Perplexity", f"{final.get('perplexity', float('nan')):.2f}", "exp(val loss)"),
            ("Best val loss", f"{best.get('val_loss', float('nan')):.4f}",
             f"@ step {best.get('iter', '—')}"),
            ("Throughput", f"{thr.get('tokens_per_sec', 0):,.0f}", "tokens / second"),
        ])

    if history:
        steps = [h[0] for h in history]
        section("Loss curves", f"Train vs. validation · iterations {steps[0]}–{steps[-1]}")
        with st.container(border=True, key="card_loss_chart"):
            chart = loss_chart(history)
            if chart is not None:
                st.altair_chart(chart, use_container_width=True)
            else:
                st.line_chart({"train": [h[1] for h in history], "val": [h[2] for h in history]})

    section("Diagnostics", "Gradient and activation health across training.")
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
    with st.expander("Loss & LR schedule (rendered)", expanded=False):
        if expdir.loss_curve_png.exists():
            st.image(str(expdir.loss_curve_png))
        else:
            st.info("No rendered loss/LR plot for this run.")


def page_attention() -> None:
    """Attention heatmaps with layer and head selectors."""
    page_header(
        "Attention Visualization",
        "Inspect what each head attends to. Rows are query positions, columns are key "
        "positions; brighter cells mean stronger attention.",
    )
    ctrl = st.columns([1, 1, 2])
    with ctrl[0]:
        expdir = experiment_selector("att_exp")
    if expdir is None:
        return
    with ctrl[1]:
        ckpt = checkpoint_selector(expdir, "att_ckpt")
    if ckpt is None:
        return
    with ctrl[2]:
        prompt = st.text_input("Prompt", value="To be, or not to")

    try:
        with st.spinner("Loading model…"):
            model, _ = get_model(str(ckpt))
            tokenizer = get_tokenizer()
        n_layers = len(model.blocks)
        sl = st.columns(2)
        layer = sl[0].slider("Layer", 0, n_layers - 1, 0)
        with st.spinner("Computing attention…"):
            att, ids = get_attention_maps(model, prompt, tokenizer, get_device_cached(), layer_idx=layer)
        n_heads = att.shape[0]
        head = sl[1].slider("Head", 0, n_heads - 1, 0)
        tokens = [tokenizer.decode([t]) for t in ids]

        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_alpha(0.0)
        ax.imshow(att[head].cpu().numpy(), cmap=_SAGE_CMAP)
        ax.set_xticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=90, fontsize=8, color="#43503E")
        ax.set_yticks(range(len(tokens)))
        ax.set_yticklabels(tokens, fontsize=8, color="#43503E")
        ax.set_title(f"Layer {layer} · Head {head}", color="#404E3B", fontsize=11, pad=12)
        for spine in ax.spines.values():
            spine.set_edgecolor("#D4D9CD")
        ax.tick_params(colors="#D4D9CD")
        fig.tight_layout()

        mid = st.columns([1, 2.2, 1])
        with mid[1]:
            with st.container(border=True, key="card_attention"):
                st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Attention visualization failed: {exc}")


def _fmt(value, default: str = "—") -> str:
    """Small formatting helper for experiment metadata."""
    return str(value) if value is not None else default


def page_experiments() -> None:
    """Browse experiment folders: config, plots, samples, and summary."""
    page_header(
        "Experiments",
        "A browser for your training runs — metadata, configuration, plots, and samples.",
    )
    expdir = experiment_selector("exp_exp")
    if expdir is None:
        return

    summary = load_json(expdir.training_summary_json)

    section("Run summary")
    if summary:
        final = summary.get("final", {})
        best = summary.get("best", {})
        repro = summary.get("reproducibility", {})
        iters = summary.get("iterations", {})
        meta_strip([
            ("Experiment", summary.get("experiment", expdir.name)),
            ("Final val loss", f"{final.get('val_loss', float('nan')):.4f}"),
            ("Best val loss", f"{best.get('val_loss', float('nan')):.4f}"),
            ("Iterations", _fmt(iters.get("final_iter"))),
            ("Wall time", f"{summary.get('wall_time_sec', 0):.1f}s"),
            ("Device", _fmt(repro.get("device"))),
            ("Git commit", _fmt(repro.get("git_commit"))[:12]),
        ])
    else:
        meta_strip([("Experiment", expdir.name), ("Status", "no summary.json")])

    st.markdown("")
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
        available = [(lbl, p) for lbl, p in pngs if p.exists()]
        if not available:
            st.info("No plots for this run.")
        else:
            cols = st.columns(2)
            for i, (label, path) in enumerate(available):
                with cols[i % 2]:
                    section(label)
                    st.image(str(path))

    with tab_samples:
        if expdir.generated_samples_txt.exists():
            st.code(expdir.generated_samples_txt.read_text(encoding="utf-8"))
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
    page_header(
        "Architecture",
        "Design choices that take this beyond a minimal educational transformer. "
        "RoPE is the project's headline architectural modification.",
    )
    for name, desc, is_key in ARCHITECTURE_HIGHLIGHTS:
        badge = ('<span class="badge key">Project modification</span>' if is_key
                 else '<span class="badge">Included</span>')
        st.markdown(
            f'<div class="arch-card {"key" if is_key else ""}">'
            f'<div class="arch-head"><h4>{html.escape(name)}</h4>{badge}</div>'
            f'<p>{html.escape(desc)}</p></div>',
            unsafe_allow_html=True,
        )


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
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    page = sidebar()
    PAGE_FUNCS[page]()


if __name__ == "__main__":
    main()