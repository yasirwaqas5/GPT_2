# Mini GPT-2 — A GPT-2-Style Transformer Trained From Scratch

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![Streamlit](https://img.shields.io/badge/Streamlit-app-ff4b4b)
![License](https://img.shields.io/badge/license-MIT-green)

A decoder-only, GPT-2-style language model implemented and trained **entirely from
scratch** — tokenization, multi-head causal self-attention, positional encoding, the
training loop, diagnostics, and inference — packaged as a clean, modular, production-
oriented Python project with a Streamlit dashboard.

> The project began life as a single engineering-report notebook
> (`notebook/GPT2_Engineering_Report.ipynb`), which remains the canonical reference.
> The codebase is a faithful, modular extraction of that notebook: the model math,
> hyperparameters, and outputs are a 1:1 port — nothing has been re-tuned or
> re-architected. Engineering quality (config, tracking, checkpointing, logging,
> decoding, UI) was layered on top across four phases.

---

## Project Overview

Mini GPT-2 is an educational-yet-rigorous transformer language model. It is small
enough to understand end-to-end, but instrumented like a real training run:
parameter accounting, throughput/memory metrics, per-layer gradient norms,
activation statistics, and attention heatmaps. Four controlled ablations
(positional encoding, activation function, tokenizer, model scale) compare design
choices head-to-head.

The default model (`mini`) is a **30.0M-parameter** decoder-only transformer
(6 layers, 6 heads, 384-dim embeddings, 256-token context) trained on the Tiny
Shakespeare corpus with the GPT-2 BPE vocabulary — roughly **4.1× smaller** than
the GPT-2 Small (124M) configuration it is benchmarked against.

## Features

- **From-scratch transformer** — causal self-attention, pre-LayerNorm blocks,
  weight-tied embedding/output head.
- **Selectable positional encodings** — learned, sinusoidal, or **RoPE**.
- **GPT-2 BPE tokenizer** (`tiktoken`, 50,257-token vocabulary).
- **Four decoding strategies** — greedy, top-k, top-p (nucleus), temperature — plus
  a side-by-side comparison tool.
- **Full training diagnostics** — loss/LR curves, gradient norms, activation
  statistics, attention heatmaps.
- **Experiment tracking** — self-contained per-run folders with config snapshot,
  metrics, summary, plots, checkpoints, and reproducibility info.
- **Checkpoint management** — `latest.pt` + `best.pt`, resume, auto-discovery.
- **Reproducibility** — deterministic seeding, git commit, environment, and device
  captured per run.
- **Streamlit dashboard** — generate text, browse experiments, inspect metrics and
  attention, all over the existing backend.
- **Controlled ablations** — positional encoding, activation, tokenizer, model scale.

## Architecture

| Component            | Choice                                                        |
| -------------------- | ------------------------------------------------------------- |
| Model family         | Decoder-only transformer (GPT-2 style)                        |
| Blocks               | Pre-LayerNorm residual (attention → MLP)                      |
| Attention            | Multi-head causal self-attention                              |
| Positional encoding  | Learned (default) · Sinusoidal · **RoPE**                     |
| Activation           | GELU (default) · ReLU · SiLU                                  |
| Tokenizer            | GPT-2 BPE via `tiktoken` (50,257 tokens)                      |
| Weight tying         | Token embedding ↔ output projection share one tensor         |
| Optimizer            | AdamW (decoupled weight decay)                                |
| LR schedule          | Linear warmup → cosine decay                                  |
| Regularization       | Dropout + gradient clipping (norm 1.0)                        |

Model presets (`config.MODEL_PRESETS`):

| Preset | n_embd | n_head | n_layer | block_size | Parameters |
| ------ | ------ | ------ | ------- | ---------- | ---------- |
| tiny   | 128    | 4      | 4       | 128        | 7.2M       |
| mini   | 384    | 6      | 6       | 256        | 30.0M      |
| large  | 512    | 8      | 8       | 256        | 51.1M      |
| gpt2_small | 768 | 12    | 12      | 1024       | 124.4M (comparison only, never trained) |

## Project Structure

```
config.py         # dataclasses, YAML config loading, presets, project paths
tokenizer.py      # BPE (main) + char-level (ablation) tokenizers
model.py          # MiniGPT architecture, attention extraction, load_pretrained
sampling.py       # decoding strategies (greedy / top-k / top-p / temperature)
trainer.py        # estimate_loss + generalized train_model (full diagnostics)
utils.py          # device/seed, data loading, batching, param counts, plotting
logging_utils.py  # timestamped, optionally-colored project logger
tracking.py       # experiment folders, checkpoint manager, reproducibility info
train.py          # entry point: training / --resume / --ablation
evaluate.py       # entry point: throughput/memory/perplexity + diagnostic plots
generate.py       # entry point + public inference API (text + comparison)
app.py            # Streamlit dashboard (imports the backend; no duplicated logic)
configs/          # tiny.yaml / mini.yaml / large.yaml
experiments/      # ablation code + per-run output folders
datasets/         # tinyshakespeare.txt (must be present; never downloaded)
notebook/         # the original, still-runnable engineering report
```

See [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for a file-by-file breakdown and the
execution flow, and [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md) for the engineering
rationale behind each choice.

## Requirements

- Python 3.10+
- PyTorch ≥ 2.0, `tiktoken`, `matplotlib`, `pyyaml`, `numpy`, `streamlit`

See [requirements.txt](requirements.txt).

## Installation

```bash
git clone <your-repo-url> Mini-GPT2
cd Mini-GPT2
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Unix: source .venv/bin/activate
pip install -r requirements.txt
```

Place the training corpus at `datasets/tinyshakespeare.txt`. The pipeline never
downloads data automatically — if the file is missing you get a clear error telling
you where to put it.

## Dataset

The default corpus is **Tiny Shakespeare** (`datasets/tinyshakespeare.txt`) —
1,115,393 characters, which the GPT-2 BPE tokenizer encodes into ~338K tokens, split
90/10 into train/validation. Any UTF-8 plain-text file works; point the pipeline at
it with `--data path/to/corpus.txt`. Data is always loaded locally and never fetched
over the network, keeping runs reproducible and dependency-free.

## Training

```bash
python train.py                          # train the default 'mini' model
python train.py --config configs/tiny.yaml
python train.py --experiment my_run      # custom experiment folder name
python train.py --resume                 # resume from this run's latest.pt
python train.py --checkpoint latest.pt   # resume from a named checkpoint
python train.py --save-interval 500      # latest.pt save cadence (iterations)
python train.py --ablation               # run the Part C ablation studies
```

A run writes everything into `experiments/<name>/` (see **Experiment Tracking**).

## Evaluation

```bash
python evaluate.py --experiment my_run   # throughput, memory, perplexity + plots
```

Reports throughput (ms/iteration, tokens/second), GPU memory (if applicable),
final loss and perplexity, and regenerates the diagnostic plots from `metrics.json`.

## Generation

```bash
python generate.py --prompt "O Romeo,"                 # auto-loads best.pt
python generate.py --strategy top_p --top-p 0.9 --prompt "The future of AI is"
python generate.py --strategy greedy --max-new-tokens 200
python generate.py --compare --prompt "The future of AI is"   # all strategies
```

## Sampling Strategies

Decoding lives in `sampling.py` as composable logit processors driving a single
autoregressive loop (`generate_sequence`), reused by both the CLI and the app.

| Strategy       | Behavior                                                         | Determinism   |
| -------------- | --------------------------------------------------------------- | ------------- |
| **Greedy**     | Always take the argmax token.                                   | Deterministic |
| **Top-K**      | Sample from the `k` highest-probability tokens (after temp).    | Stochastic    |
| **Top-P**      | Sample from the smallest set with cumulative prob ≥ `p`.        | Stochastic    |
| **Temperature**| Sample from the full temperature-scaled distribution.          | Stochastic    |

Configurable: `temperature`, `top_k`, `top_p`, `max_new_tokens`. Sampling is
reproducible when a seed is supplied. `python generate.py --compare` runs the same
prompt through greedy, top-k, top-p and two temperatures (0.2 and 1.5) and writes a
side-by-side comparison (`generation_comparison.md` / `.json`) into the experiment
folder, with notes on determinism, diversity, repetition, creativity, and randomness.

## RoPE Explanation

**RoPE (Rotary Positional Embeddings)** is the project's headline architectural
modification beyond a minimal educational transformer.

Instead of *adding* a position vector to token embeddings (the learned/sinusoidal
approach), RoPE **rotates** the query and key vectors by an angle proportional to
their absolute position before computing attention. Because attention depends on the
dot-product between a query and a key, this rotation makes the score a function of
their **relative** offset — position information is injected directly into the
attention mechanism rather than the residual stream.

Advantages: relative-position awareness, no learned position parameters, and better
generalization to sequence lengths not seen during training. In this codebase RoPE is
selectable via `pos_type: rope` and is applied inside `CausalSelfAttention` (see
`model.apply_rope`), sharing the exact same architecture as the other encodings so
the positional-encoding ablation is a fair comparison.

## Experiment Tracking

Every run produces a self-contained folder:

```
experiments/<name>/
  config.yaml                 # snapshot of the exact config used
  metrics.json                # per-step history, grad norms, activations, GPU stats
  training_summary.json       # final/best losses, throughput, reproducibility info
  parameter_report.json       # parameter breakdown + GPT-2 Small comparison
  generated_samples.txt       # post-training text samples
  generation_comparison.md    # (optional) strategy comparison
  checkpoints/latest.pt       # most recent checkpoint (configurable interval)
  checkpoints/best.pt         # best validation loss so far
  plots/loss_curve.png  gradient_norms.png  attention_heatmap.png  activation_statistics.png
  logs/train.log              # plain-text run log
```

`training_summary.json` records the git commit, Python/OS/package versions, device,
and seed so any run can be reproduced.

## Checkpointing

Checkpoints are managed by `tracking.CheckpointManager` and written into each run's
`checkpoints/` folder:

- **`latest.pt`** — saved on a configurable interval (`--save-interval`, default the
  config's `eval_interval`) and always at the end of training.
- **`best.pt`** — overwritten whenever validation loss improves.

Each checkpoint stores the model weights, optimizer state, iteration, validation loss,
and the full architectural config — so a single file is enough to **resume** training
(`--resume` / `--checkpoint`) or to **rebuild** the model for evaluation/generation
(`model.load_pretrained`). Discovery is automatic: `--resume` finds `latest.pt`, while
`generate.py`/`evaluate.py` prefer `best.pt`. The checkpoint schema is stable across
Phases 1–3.

## Streamlit Dashboard

```bash
streamlit run app.py
```

Pages:

- **Home** — project overview, architecture summary, highlights.
- **Generate** — prompt, strategy selector, temperature/top-k/top-p/max-token
  sliders, checkpoint selector, generated text, download, and a compare-all-strategies
  tool.
- **Training Metrics** — loss/validation curves, perplexity, gradient norms,
  activation statistics.
- **Attention** — attention heatmaps with layer and head selectors.
- **Experiments** — browse experiment folders and inspect config, plots, samples,
  and summary.
- **Architecture** — the "Architectural Improvements" highlights (RoPE first).

The app imports inference from `generate.py`/`sampling.py` — it never re-implements
decoding.

## Deployment Instructions

The app is a standard Streamlit application and deploys to Streamlit Community Cloud,
a container, or any host that runs `streamlit run app.py`.

1. Ensure `requirements.txt` is installed in the target environment.
2. Streamlit configuration (wide layout, dark theme, headless server) is committed in
   `.streamlit/config.toml`.
3. `runtime.txt` pins the Python version for platforms that read it.
4. Provide at least one trained experiment folder (or train one on the host) so the
   dashboard has checkpoints and metrics to display.

```bash
# local production-style launch
streamlit run app.py --server.headless true
```

## Screenshots

_Placeholders — add images under `docs/` and update these links._

- Home: `![Home](docs/screenshot_home.png)`
- Generate: `![Generate](docs/screenshot_generate.png)`
- Training Metrics: `![Metrics](docs/screenshot_metrics.png)`
- Attention: `![Attention](docs/screenshot_attention.png)`

## Example CLI Commands

```bash
# --- Training ---
python train.py                                   # train 'mini' (default)
python train.py --config configs/tiny.yaml        # train a different preset
python train.py --experiment run_rope             # named experiment folder
python train.py --resume                           # resume from latest.pt
python train.py --checkpoint best.pt               # resume from a named checkpoint
python train.py --save-interval 500                # checkpoint every 500 iters
python train.py --ablation                         # run the Part C ablations

# --- Evaluation ---
python evaluate.py                                 # evaluate the 'mini' run
python evaluate.py --experiment run_rope           # evaluate a specific run

# --- Generation ---
python generate.py --prompt "To be, or not to"     # default (top-k)
python generate.py --strategy greedy --max-new-tokens 200
python generate.py --strategy top_p --top-p 0.9 --temperature 0.8 --prompt "Once"
python generate.py --strategy top_k --top-k 40 --prompt "O Romeo,"
python generate.py --compare --prompt "The future of AI is"   # all strategies

# --- Dashboard ---
streamlit run app.py
```

## Future Improvements

- Full-scale training run at the GPT-2 Small (124M) configuration on GPU.
- KV-cache for faster autoregressive generation.
- Repetition penalty / no-repeat-ngram decoding options.
- Additional datasets via the existing BPE pipeline (multilingual / domain text).
- Instruction fine-tuning (LoRA) and preference alignment (DPO/RLHF) on the base model.
- Mixed-precision / `torch.compile` training paths.

## Acknowledgements

- Architecture and training approach inspired by OpenAI's GPT-2 and Andrej Karpathy's
  nanoGPT / "Let's build GPT" educational work.
- Tiny Shakespeare dataset (character-RNN corpus, Karpathy).
- GPT-2 BPE tokenizer via [`tiktoken`](https://github.com/openai/tiktoken).
- Built as an ML-engineering study for the Celebal Technologies internship.

## License

Released under the **MIT License**. See [LICENSE](LICENSE).
