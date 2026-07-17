# Design Decisions

This document explains the engineering and modelling choices behind Mini GPT-2.
The model math and hyperparameters are a faithful 1:1 port of the source notebook
(`notebook/GPT2_Engineering_Report.ipynb`); the surrounding architecture (config,
tracking, decoding, UI) was designed for clarity, reproducibility, and
maintainability.

Each decision below is documented in the same shape:

- **What it is** — a one-line description.
- **Why it was chosen** — the motivation in this project's context.
- **Advantages** — what it buys us.
- **Tradeoffs** — what it costs.
- **Alternatives considered** — what else was on the table.

---

## Modelling decisions

### 1. Decoder-only Transformer

- **What it is.** A stack of pre-LayerNorm transformer blocks (causal self-attention
  → MLP, each with a residual connection) with a single autoregressive language-
  modelling objective. There is no encoder and no cross-attention.
- **Why it was chosen.** The goal is next-token prediction (generative language
  modelling). The decoder-only design is exactly GPT-2's, so it is the most direct
  vehicle for studying GPT-2 internals from scratch.
- **Advantages.** Conceptually simple; one objective (cross-entropy on shifted
  tokens); the same weights handle any prompt length up to the context window; scales
  smoothly from `tiny` to `large`.
- **Tradeoffs.** Not ideal for tasks that benefit from a bidirectional encoder
  (classification, extractive QA); causal masking means each position only sees the
  past, which is the point but limits it to generation-style tasks.
- **Alternatives considered.** Encoder-only (BERT-style, bidirectional — wrong
  objective for generation); encoder-decoder (T5-style — extra machinery with no
  benefit for pure language modelling).

### 2. GPT-2 BPE Tokenizer

- **What it is.** Byte-pair encoding using GPT-2's real 50,257-token vocabulary via
  `tiktoken` (`tokenizer.BPETokenizer`). A character-level tokenizer is also kept
  (`CharTokenizer`) purely for the tokenizer ablation.
- **Why it was chosen.** Subword tokenization is what production GPT-2 uses; it lets
  the model operate on realistic units and keeps sequences short relative to
  characters.
- **Advantages.** Compact sequences (fewer tokens per sentence → longer effective
  context and cheaper attention); open-vocabulary via byte fallback; directly
  comparable to real GPT-2.
- **Tradeoffs.** A large embedding table (50,257 × `n_embd`) dominates the parameter
  count at small scales (65% of `mini`); BPE cross-entropy is not directly comparable
  to char-level cross-entropy (different units).
- **Alternatives considered.** Character-level (tiny vocab, trivial, but very long
  sequences and weaker semantics — kept only for the ablation); word-level (huge,
  sparse vocabulary with OOV problems); training a fresh BPE vocab (unnecessary when
  GPT-2's is available and standard).

### 3. RoPE (Rotary Positional Embeddings) — the architectural modification

- **What it is.** A positional-encoding scheme that rotates query/key vectors by an
  angle proportional to absolute position before attention, so the attention score
  becomes a function of *relative* position (`model.apply_rope`). Selected via
  `pos_type: rope`.
- **Why it was chosen.** It is the project's deliberate step beyond a minimal
  educational GPT: a modern, widely-adopted (LLaMA, GPT-NeoX) encoding that improves
  on learned/sinusoidal positions, and it slots into the existing attention module so
  the positional-encoding ablation stays fair.
- **Advantages.** Encodes relative position directly in attention; adds **no learned
  parameters**; extrapolates better to sequence lengths unseen in training; a clean,
  self-contained modification of the attention path.
- **Tradeoffs.** A small per-step compute cost (the rotation); slightly more subtle to
  reason about than an additive table; benefits are most visible at longer contexts
  than Tiny Shakespeare demands.
- **Alternatives considered.** Learned absolute embeddings (GPT-2 default — simple but
  no relative awareness and no length extrapolation; kept as the default option);
  sinusoidal (fixed, parameter-free, but still absolute; kept as an option); ALiBi
  (relative bias on scores — a reasonable alternative, but RoPE is the more prevalent
  modern choice).

### 4. Weight Tying

- **What it is.** The token-embedding matrix and the output projection (`lm_head`)
  share one weight tensor (`self.token_emb.weight = self.lm_head.weight`).
- **Why it was chosen.** Input and output token spaces are the same vocabulary;
  sharing the representation is both parameter-efficient and a well-established
  regularizer for language models.
- **Advantages.** Removes a full `vocab × n_embd` matrix (~19M params at `mini`
  scale); ties input/output semantics; typically improves generalization.
- **Tradeoffs.** Input and output representations cannot specialize independently;
  couples two roles into one tensor (a minor constraint in practice).
- **Alternatives considered.** Separate embedding and output matrices (more capacity,
  more parameters, more overfitting risk at this scale); the tied choice matches GPT-2
  and nanoGPT.

### 5. GELU Activation

- **What it is.** The Gaussian Error Linear Unit activation in the feed-forward
  blocks (`FeedForward`, default of `pos`/`activation` selectors).
- **Why it was chosen.** GELU is GPT-2's activation and the transformer default; it is
  smooth and empirically trains language models more stably than ReLU.
- **Advantages.** Smooth, non-monotonic gating that tends to give slightly better
  transformer convergence; matches reference GPT-2.
- **Tradeoffs.** Marginally more expensive than ReLU; the difference from SiLU/ReLU is
  small at this scale (quantified in the activation ablation).
- **Alternatives considered.** ReLU (cheaper, simpler, but a small quality cost) and
  SiLU/Swish (comparable to GELU) — both are selectable and compared in the ablation.

---

## Optimization decisions

### 6. AdamW Optimizer

- **What it is.** Adam with **decoupled** weight decay (`torch.optim.AdamW`,
  `weight_decay=0.1`).
- **Why it was chosen.** It is the de-facto standard for transformer LMs: adaptive
  per-parameter learning rates plus correctly-applied L2 regularization.
- **Advantages.** Robust, fast convergence with little tuning; decoupled decay
  regularizes without corrupting the adaptive moment estimates (the classic Adam+L2
  bug).
- **Tradeoffs.** Two extra optimizer-state tensors per parameter (higher memory than
  SGD); adaptive methods can generalize slightly worse than well-tuned SGD in some
  regimes.
- **Alternatives considered.** Plain Adam (weight decay interacts badly with the
  moments); SGD+momentum (needs careful tuning, slower for transformers); Lion/Adafactor
  (memory-lean, but off the beaten path for a reference GPT-2).

### 7. Learning-Rate Warmup

- **What it is.** A linear ramp of the learning rate from ~0 to `max_lr` over the
  first `warmup_iters` steps (`trainer.get_lr`).
- **Why it was chosen.** Freshly initialized transformers are unstable under a large
  initial learning rate; warmup lets Adam's moment estimates settle first.
- **Advantages.** Avoids early loss spikes/divergence; a near-universal, low-risk
  practice for transformer training.
- **Tradeoffs.** Adds a hyperparameter (`warmup_iters`); the first steps make little
  progress by design.
- **Alternatives considered.** No warmup (risk of early instability); slower constant
  LR from the start (wastes budget). Warmup is the standard compromise.

### 8. Cosine Learning-Rate Decay

- **What it is.** After warmup the LR follows a cosine curve from `max_lr` down to a
  small floor (`max_lr/10`) over the remaining steps.
- **Why it was chosen.** Cosine decay is strongly associated with good final loss for
  language models and is the GPT-style default.
- **Advantages.** Smooth annealing (large early steps for fast progress, small late
  steps for fine convergence); no discrete schedule tuning.
- **Tradeoffs.** The schedule is tied to a known `max_iters`; changing the training
  length changes the whole curve; less flexible than metric-driven schedules.
- **Alternatives considered.** Constant LR (simpler, usually worse final loss); step
  decay (needs hand-picked milestones); `ReduceLROnPlateau` (reactive, but less
  predictable and reproducible than a fixed cosine curve).

### 9. Gradient Clipping

- **What it is.** Global gradient-norm clipping at 1.0 each step
  (`torch.nn.utils.clip_grad_norm_(..., grad_clip)`), applied after backprop and
  before the optimizer step.
- **Why it was chosen.** A cheap safety net against occasional exploding gradients
  that would otherwise destabilize training.
- **Advantages.** Prevents rare large updates from derailing a run; effectively free;
  standard for transformer training.
- **Tradeoffs.** Clipping biases the update direction when it triggers; the threshold
  (1.0) is a mild hyperparameter.
- **Alternatives considered.** No clipping (riskier); value clipping (less principled
  than norm clipping); adaptive clipping (extra complexity for little gain here).

---

## Inference decisions

### 10. Sampling Strategies (Greedy · Top-K · Top-P · Temperature)

- **What it is.** Four decoding strategies implemented as composable logit processors
  feeding one autoregressive loop (`sampling.py`): greedy argmax, top-k truncation,
  top-p (nucleus) truncation, and pure temperature sampling.
- **Why it was chosen.** Different tasks want different points on the
  determinism↔diversity spectrum; providing all four (and a comparison tool) makes the
  tradeoffs explicit and reproducible.
- **Advantages.** One shared loop → no duplicated inference code; each strategy is a
  small, testable function; seeded sampling is reproducible; greedy is deterministic
  when repeatability matters.
- **Tradeoffs.** More knobs to expose (temperature/top-k/top-p); no single "best"
  strategy — the user must choose. Greedy is prone to repetition; high temperature
  trades coherence for novelty.
- **Alternatives considered.** Beam search (better for constrained/structured outputs,
  but heavier and worse for open-ended creative text); a single fixed strategy (less
  educational, less flexible); repetition-penalty/no-repeat-ngram (noted as future
  work). The model's own `MiniGPT.generate` is retained unchanged for notebook parity,
  while all extended decoding funnels through `sampling.py`.

---

## Engineering decisions

### 11. Experiment Tracking

- **What it is.** Each run writes a self-contained `experiments/<name>/` folder —
  config snapshot, `metrics.json`, `training_summary.json`, `parameter_report.json`,
  samples, plots, checkpoints, logs, and reproducibility info (`tracking.ExperimentDir`,
  `collect_repro_info`).
- **Why it was chosen.** Reproducibility and comparability: a run should be fully
  described by its own folder, with no reliance on external state or memory of the
  command used.
- **Advantages.** Self-documenting runs; trivial to compare/browse (the app reads these
  folders directly); captures git commit, environment, device, and seed for
  reproduction; no external tracking service required.
- **Tradeoffs.** Some duplication across runs (each folder re-snapshots the config);
  no built-in cross-run dashboard beyond the app; disk usage grows with runs.
- **Alternatives considered.** MLflow / Weights & Biases (powerful, but heavy external
  dependencies and network/services for a self-contained study); a single flat metrics
  file (loses per-run isolation and reproducibility metadata).

### 12. Checkpoint Management

- **What it is.** `tracking.CheckpointManager` writes `latest.pt` on a configurable
  interval and `best.pt` on validation improvement; checkpoints carry weights,
  optimizer state, iteration, val loss, and the full config, enabling resume and
  rebuild (`model.load_pretrained`). Discovery is automatic.
- **Why it was chosen.** Long runs must survive interruption and support resuming;
  evaluation/generation must rebuild the exact trained model from a single file.
- **Advantages.** `best.pt` preserves the best model even if later steps regress;
  self-describing checkpoints (config travels with weights) make loading robust;
  auto-discovery removes manual path juggling; the loop hook adds this without changing
  training numerics.
- **Tradeoffs.** Storing optimizer state roughly triples checkpoint size vs
  weights-only; keeping two checkpoints doubles footprint per run.
- **Alternatives considered.** Weights-only checkpoints (smaller, but can't resume);
  keeping every step's checkpoint (simple, but wasteful); an external checkpoint
  service (unnecessary for local runs).

### 13. Streamlit UI

- **What it is.** A multi-page Streamlit dashboard (`app.py`) — Home, Generate,
  Training Metrics, Attention, Experiments, Architecture — built entirely on the
  existing backend.
- **Why it was chosen.** An interactive UI makes the model and its diagnostics
  tangible (generation, attention, metrics, experiment browsing) with minimal code,
  and Streamlit is pure-Python and easy to deploy.
- **Advantages.** Fast to build and maintain; imports inference from `generate.py`
  (zero duplicated logic); deploys to Streamlit Community Cloud or any container;
  dark-theme friendly and responsive out of the box.
- **Tradeoffs.** Streamlit's re-run execution model requires caching (`st.cache_resource`)
  to keep model loads cheap; less layout control than a bespoke web app; single-user
  oriented.
- **Alternatives considered.** Gradio (the notebook's original demo — simpler for a
  single generate box, but weaker for multi-page dashboards); Flask/FastAPI + custom
  frontend (far more code and maintenance); a CLI only (loses the visual, interactive
  value).

---

## Appendix — Conversion history (notebook → modular project)

The project was built in reviewed phases. Model math and hyperparameters were held
constant throughout; only engineering scaffolding was added.

**Phase 1 — Notebook → modules.** The notebook's 18 sections were extracted into
focused modules (`config`, `tokenizer`, `model`, `utils`, `trainer`, `train`,
`generate`, `evaluate`, `experiments/`). Globals (`device`, `enc`, `weight_decay`,
`grad_clip`) became explicit arguments with notebook-matching defaults; the dataset is
loaded locally only (no hidden downloads); plotting is headless (`Agg`). Duplicate
checkpoint-loading was consolidated into `model.load_pretrained`.

**Phase 2 — Engineering quality (no behavior change).** Added `logging_utils.py`
(timestamped logger) and `tracking.py` (per-run folders, `CheckpointManager`,
reproducibility). `train_model` gained an optional `on_eval` hook for `latest`/`best`
saving — with `on_eval=None` the loop is byte-for-byte Phase 1, and `torch.save`
consumes no RNG, so numerics are identical. `set_seed` additionally seeds
`random`/`numpy` and cuDNN flags (unused by the CPU path → no change).

**Phase 3 — Extended inference + UI.** Added `sampling.py` (four decoding strategies
as one shared loop; `MiniGPT.generate` left untouched for parity), turned `generate.py`
into the public inference API (`generate_text`, `compare_strategies`, `--compare`), and
built the Streamlit dashboard (`app.py`) on top of the backend with no duplicated
decoding.

**Phase 4 — Docs, deployment, polish.** Validation, documentation
(`README`, this file, `PROJECT_STRUCTURE.md`), deployment config
(`.streamlit/config.toml`), and repository polish (dead-code and unused-import removal).
No algorithm, model, optimizer, checkpoint-format, or inference changes.

**Verification note.** `mini`-scale training (batch 64 × 256 context × 50,257 vocab)
allocates a multi-GB logits tensor and OOMs on the CPU-only development box, so every
pipeline path was verified end-to-end with a tiny throwaway config that exercises the
identical code. On adequate hardware the default `python train.py` runs unchanged.
