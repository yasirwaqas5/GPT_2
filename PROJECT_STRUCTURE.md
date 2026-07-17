# Project Structure

A file-by-file map of the repository, the responsibility of each module, and how the
pieces fit together at runtime.

## Directory layout

```
Mini-GPT2/
├── config.py                # configuration: dataclasses, YAML loading, presets, paths
├── tokenizer.py             # BPE + char-level tokenizers, train/val split
├── model.py                 # MiniGPT architecture, attention extraction, checkpoint load
├── sampling.py              # decoding strategies (greedy/top-k/top-p/temperature)
├── trainer.py               # estimate_loss + generalized training loop
├── utils.py                 # device/seed, data, batching, param counts, plotting
├── logging_utils.py         # timestamped, optionally-colored project logger
├── tracking.py              # experiment folders, checkpoint manager, reproducibility
│
├── train.py                 # ENTRY POINT — training / resume / ablations
├── evaluate.py              # ENTRY POINT — metrics + diagnostic plots
├── generate.py              # ENTRY POINT + public inference API (text, comparison)
├── app.py                   # ENTRY POINT — Streamlit dashboard
│
├── configs/                 # per-preset training configs
│   ├── tiny.yaml
│   ├── mini.yaml            # default
│   └── large.yaml
│
├── experiments/             # ablation CODE + per-run OUTPUT folders
│   ├── __init__.py          # exposes run_all_ablations, run_param_comparison
│   ├── ablations.py         # Part C ablations (positional/activation/tokenizer/scale)
│   ├── param_comparison.py  # GPT-2 Small parameter comparison
│   └── <run-name>/          # (generated) one folder per training run
│
├── datasets/
│   └── tinyshakespeare.txt  # training corpus (local only, never downloaded)
│
├── notebook/
│   └── GPT2_Engineering_Report.ipynb   # canonical source of truth
│
├── checkpoints/ plots/ reports/ logs/  # top-level dirs ensured at startup
│
├── .streamlit/
│   └── config.toml          # Streamlit layout / theme / server settings
│
├── requirements.txt  runtime.txt  .gitignore
├── README.md  DESIGN_DECISIONS.md  PROJECT_STRUCTURE.md  LICENSE
```

Directories at a glance:

| Directory      | Responsibility                                                        |
| -------------- | -------------------------------------------------------------------- |
| `configs/`     | Human-editable YAML training configs, one per model preset.          |
| `experiments/` | Ablation code **and** generated per-run output folders.              |
| `datasets/`    | Local training corpora (no network fetches).                         |
| `notebook/`    | The original engineering report — the canonical reference.           |
| `checkpoints/`, `plots/`, `reports/`, `logs/` | Top-level dirs created on startup for compatibility. |
| `.streamlit/`  | Streamlit app configuration.                                         |

## Python files and their responsibilities

### Library modules (no side effects on import)

| File               | Responsibility |
| ------------------ | -------------- |
| `config.py`        | `ModelConfig` / `TrainingConfig` / `ExperimentConfig` dataclasses, `load_config` (YAML → typed config), `MODEL_PRESETS`, project path constants, `SEED`. |
| `tokenizer.py`     | `BPETokenizer` (GPT-2 BPE via `tiktoken`), `CharTokenizer` (ablation), `split_data` (train/val). |
| `model.py`         | The transformer: `CausalSelfAttention`, `FeedForward`, `Block`, `MiniGPT` (+ its `generate`), RoPE/sinusoidal helpers, `get_attention_maps`, and `load_pretrained` (rebuild a model from a checkpoint). |
| `sampling.py`      | Decoding primitives (`apply_temperature`, `top_k_filter`, `top_p_filter`, `sample_next`) and the single autoregressive `generate_sequence` loop. The extended inference surface. |
| `trainer.py`       | `estimate_loss` and `train_model` — the generalized training loop with warmup+cosine LR, gradient clipping, diagnostics, and an optional `on_eval` checkpoint hook. |
| `utils.py`         | `set_seed`, `get_device`, `configure_console`, `load_dataset`, `make_get_batch`, `count_params_breakdown`/`print_breakdown`, `load_report`, and all plotting helpers. |
| `logging_utils.py` | `setup_logging` / `get_logger` — one project logger with timestamps and optional ANSI color (auto-off when output is redirected). |
| `tracking.py`      | `ExperimentDir` (per-run paths + creation), `CheckpointManager` (latest/best + discovery), `collect_repro_info`, `ensure_base_dirs`, `write_json`, `list_experiments`. |

### Entry points

| File          | Responsibility |
| ------------- | -------------- |
| `train.py`    | Orchestrates a training run: load config/data, build model, resume if requested, train (with checkpointing), then save reports/plots/samples. `--ablation` runs Part C instead. |
| `evaluate.py` | Loads a run's `metrics.json`, reports throughput/memory/perplexity, and regenerates diagnostic plots (incl. attention). |
| `generate.py` | Public inference API **and** CLI: `generate_text`, `compare_strategies`, `save_comparison`, plus argument parsing for prompts, strategies, and `--compare`. |
| `app.py`      | Streamlit dashboard. Imports inference from `generate.py`/`sampling.py`; contains only UI/presentation code. |

### Experiment package

| File                             | Responsibility |
| -------------------------------- | -------------- |
| `experiments/__init__.py`        | Re-exports `run_all_ablations`, `run_param_comparison`. |
| `experiments/ablations.py`       | The four Part C ablations (positional encoding, activation, tokenizer, model scale), each reusing `MiniGPT` + `train_model`. |
| `experiments/param_comparison.py`| Instantiates (never trains) GPT-2 Small to compare parameter counts. |

## Module dependency graph

```mermaid
graph TD
    subgraph Entry points
        TRAIN[train.py]
        EVAL[evaluate.py]
        GEN[generate.py]
        APP[app.py]
    end

    subgraph Library
        CFG[config.py]
        TOK[tokenizer.py]
        MOD[model.py]
        SMP[sampling.py]
        TR[trainer.py]
        UT[utils.py]
        LOG[logging_utils.py]
        TRK[tracking.py]
    end

    subgraph Experiments
        ABL[experiments/ablations.py]
        PAR[experiments/param_comparison.py]
    end

    TRAIN --> CFG & TOK & MOD & TR & UT & TRK & LOG & ABL
    EVAL --> CFG & TOK & MOD & UT & TRK & LOG
    GEN --> CFG & TOK & MOD & SMP & TRK & UT & LOG
    APP --> GEN & SMP & MOD & TOK & TRK & CFG

    TR --> LOG
    TRK --> CFG & LOG
    SMP --> MOD
    ABL --> MOD & TR & TOK & UT & CFG
    PAR --> MOD & UT & CFG
    UT --> CFG
```

Key rules the graph encodes:

- **`config.py` is the root** — everything reads paths/presets/`SEED` from it; it
  imports nothing project-local.
- **Inference has one home.** `sampling.py` owns decoding; `generate.py` wraps it as
  the public API; `app.py` imports from `generate.py`/`sampling.py` and never
  re-implements decoding.
- **`trainer.py` stays UI-agnostic** — it logs via `logging_utils` and exposes an
  `on_eval` hook, but knows nothing about experiment folders. `train.py` wires
  `CheckpointManager.on_eval` into it.

## Execution flows

### Training — `python train.py`

```
train.main()
  └─ run_training(args)
       1. ensure_base_dirs()                         # tracking.py
       2. load_config(args.config)                   # config.py  → ExperimentConfig
       3. ExperimentDir(root, name).create()         # tracking.py → experiments/<name>/
       4. setup_logging(expdir.log_file)             # logging_utils.py
       5. set_seed(); get_device()                   # utils.py
       6. collect_repro_info(device)                 # tracking.py (git/env/device/seed)
       7. load_dataset() → BPETokenizer.encode       # utils.py + tokenizer.py
       8. split_data(); make_get_batch()             # tokenizer.py + utils.py
       9. build_model()                              # model.py (MiniGPT)
      10. count_params_breakdown + run_param_comparison   # utils.py + experiments/
      11. resolve_resume()                           # optional --resume / --checkpoint
      12. CheckpointManager(expdir, cfg, vocab, ...) # tracking.py
      13. train_model(..., on_eval=ckpt_mgr.on_eval) # trainer.py  ← the loop
      14. estimate_loss()                            # trainer.py  (final val)
      15. ckpt_mgr.finalize()                        # writes latest.pt + best.pt
      16. save_plots + save_reports + save_samples   # utils.py + tracking.py + model.py
      17. log_experiment_summary()
```

Inside step 13, `train_model` calls `on_eval(it, losses, model, optimizer)` at each
evaluation step; `CheckpointManager` uses that to write `latest.pt` (on the save
interval) and `best.pt` (on validation improvement). With `on_eval=None` the loop is
identical to the notebook.

### Generation — `python generate.py`

```
generate.main()
  1. load_config → ExperimentDir(root, name)         # config.py + tracking.py
  2. resolve_checkpoint()  → best.pt (or --checkpoint)
  3. model.load_pretrained(ckpt, device)             # model.py
  4. BPETokenizer()                                  # tokenizer.py
  5a. normal:  generate_text(...)                    # generate.py → sampling.generate_sequence
  5b. --compare: compare_strategies(...) → save_comparison(expdir, ...)
```

### Evaluation — `python evaluate.py`

```
evaluate.main()
  1. load_config → ExperimentDir                     # config.py + tracking.py
  2. load_report(expdir.metrics_json)                # utils.py
  3. report_metrics(history, gpu_stats)              # throughput / perplexity
  4. plot_loss_lr / plot_grad_norms / plot_activations   # utils.py
  5. load_pretrained + get_attention_maps → plot_attention_maps
```

### Dashboard — `streamlit run app.py`

```
app.main()
  ├─ st.set_page_config(layout="wide")               # from .streamlit/config.toml too
  ├─ sidebar()  → list_experiments()                 # tracking.py (latest detection)
  └─ dispatch to the selected page:
        Home / Architecture      → static content
        Generate                 → get_model()+generate_text()/compare_strategies()
        Training Metrics         → load_json(metrics/summary) + charts + plot images
        Attention                → get_attention_maps() + matplotlib heatmap
        Experiments              → browse ExperimentDir files (config/plots/samples/summary)
```

`get_model()` is wrapped in `st.cache_resource` keyed by checkpoint path, so switching
pages does not reload the model.

## How the core modules interact

- **`train.py` ↔ `trainer.py`** — `train.py` prepares data, model, config, and a
  `CheckpointManager`, then delegates the loop to `trainer.train_model`, passing the
  checkpoint hook. `trainer.py` returns a report dict (history, grad norms,
  activations, GPU stats, final optimizer/iter).
- **`train.py` ↔ `tracking.py`** — all output paths, checkpoint writing, reproducibility
  info, and directory creation come from `tracking.py`.
- **`model.py` ↔ `sampling.py`** — `sampling.generate_sequence` calls `model.forward`
  each step and applies a strategy to the logits; the model's own `generate` is kept
  only for notebook parity.
- **`generate.py` ↔ `sampling.py`/`model.py`** — `generate.py` loads the model
  (`model.load_pretrained`), encodes with the tokenizer, and drives decoding through
  `sampling`. It is the single inference API.
- **`app.py` ↔ `generate.py`** — the UI calls `generate_text` / `compare_strategies`
  and reads `ExperimentDir` artifacts; it contains no decoding logic.
- **`config.py` ↔ everything** — the typed config and path constants flow outward to
  every module; `config.py` has no project-local imports, keeping the dependency graph
  acyclic.
- **`tokenizer.py` / `utils.py`** — `tokenizer.py` turns text into token tensors;
  `utils.make_get_batch` turns those into training batches; both are used by `train.py`
  and the ablations.
