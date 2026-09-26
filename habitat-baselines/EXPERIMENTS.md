# CommNav Experiments

This document defines the public-facing experiment surface for the CommNav
release. The goal is to keep a small set of documented entrypoints while
preserving the original implementation and config behavior.

## Supported workflows

The release currently documents five main workflows and one optional data step:

1. Train the baseline navigation policy.
2. Train the structured COMM module.
3. Train the text COMM module.
4. Train the communication-enabled navigation policy.
5. Evaluate a trained navigation checkpoint.
6. Optionally generate natural-language COMM training data from structured data.

The recommended wrappers for these workflows live in
`habitat-baselines/scripts/release/`.

## Expected artifact layout

The following layout includes optional, user-supplied training data:

```text
crowd-navigation/
├── checkpoints/
│   ├── baseline/
│   ├── comm_nav/
│   └── evaluation/
├── habitat-baselines/
│   ├── communication_data/
│   │   ├── communication_data_full.csv
│   │   ├── communication_data_prompts.csv
│   │   └── ...
│   └── comm_checkpoints/
│       ├── numeric/
│       └── text/
```

## Artifact matrix

| Workflow | Main config / script | Required inputs | Main outputs |
| --- | --- | --- | --- |
| Baseline policy training | `scripts/release/train_baseline.sh` | Habitat datasets, simulator assets | `checkpoints/baseline/` |
| Structured COMM training | `communication_module_train.py` or `scripts/release/train_comm_module_numeric.sh` | `communication_data/communication_data_full.csv` | `comm_checkpoints/numeric/` |
| Text COMM training | `communication_module_text_train.py` or `scripts/release/train_comm_module_text.sh` | `communication_data/communication_data_prompts.csv`, local HF encoder weights | `comm_checkpoints/text/` |
| Text data generation (optional) | `communication_collect_prompts.py` | `communication_data/communication_data_padded.csv`, provider API key | `communication_data/communication_data_prompts.csv` |
| CommNav policy training | `scripts/release/train_commnav.sh` | COMM checkpoint, baseline initialization policy checkpoint (or an explicit resume state), Habitat datasets | `checkpoints/training/comm_nav/` |
| Evaluation | `scripts/release/eval_commnav.sh` | trained navigation checkpoint and the COMM checkpoint selected by `COMM_MODE` | `checkpoints/evaluation/`, metrics, videos |

## Release wrappers

The wrappers use environment variables instead of editing SLURM scripts.
Numeric COMM inference defaults to CPU, matching the original paper code. Set
`NUMERIC_COMM_DEVICE=trainer` only if you intentionally want it to run on the
trainer's configured CPU/GPU device.

### Baseline

```bash
cd habitat-baselines
scripts/release/train_baseline.sh
```

The release default is the paper's 200M-step baseline schedule. For the
published multi-GPU setup, set `NUM_ENVIRONMENTS=24` and launch the wrapper
through your cluster's four-process distributed runner.

Useful overrides:

```bash
CONFIG_NAME=crowd_nav/plausible_navigation/train_baseline_release.yaml \
CHECKPOINT_DIR=/abs/path/to/checkpoints/baseline \
TENSORBOARD_DIR=/abs/path/to/tb/baseline \
VIDEO_DIR=/abs/path/to/video/baseline \
NUM_ENVIRONMENTS=2 \
SEED=100 \
TOTAL_NUM_STEPS=200000000 \
scripts/release/train_baseline.sh
```

Training wrappers default to 24 environments. With the default two PPO
minibatches, use at least two environments. A one-environment diagnostic run
also requires `habitat_baselines.rl.ppo.num_mini_batch=1` as a script argument.

### Structured COMM

```bash
cd habitat-baselines
python communication_module_train.py \
  --data-csv communication_data/communication_data_full.csv \
  --output-dir comm_checkpoints/numeric
```

### Text COMM

```bash
cd habitat-baselines
python communication_module_text_train.py \
  --data-csv communication_data/communication_data_prompts.csv \
  --checkpoint-path comm_checkpoints/text/best_text_comm_checkpoint.pt
```

### Text data generation

To generate a text CSV from your own compatible structured observations, run
the opt-in provider step explicitly:

```bash
cd habitat-baselines
export GEMINI_API_KEY='...'
python communication_collect_prompts.py \
  --input-csv communication_data/communication_data_padded.csv \
  --output-csv communication_data/communication_data_prompts.csv \
  --sample-every 50 \
  --max-workers 2
```

The collector resumes by row content and retains source-row sampling indices,
so restarting a partially completed job does not select a different subset.

### Optional LLM-to-text COMM

The structured `numeric` pathway is the default and reproduces the paper's
COMM flow. The opt-in `llm_text` pathway implements the paper's COMML flow: it
sends the same 100-step structured message to an OpenAI-compatible endpoint,
receives a natural-language utterance, and passes that utterance through the
separately trained frozen-BERT COMM checkpoint.

```bash
cd habitat-baselines
export GEMINI_API_KEY='...'
COMM_MODE=llm_text \
LLM_MODEL=your-provider-model-id \
scripts/release/eval_commnav.sh
```

Optional provider overrides are `TEXT_COMM_ENCODER`, `TEXT_MAX_LENGTH`,
`LLM_API_KEY_ENV`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_TRAJECTORY_LENGTH`,
`LLM_MAX_TOKENS`, `LLM_TIMEOUT_SECONDS`, and `LLM_MAX_RETRIES`. Keep
`LLM_TRAJECTORY_LENGTH=100` for the paper protocol. The encoder must already be
available locally because runtime loading uses `local_files_only=True`.

This mode is evaluation-oriented: every new structured message can produce an
external API request, with corresponding latency, cost, and data-sharing
implications. Hosted model revisions can also affect exact reproducibility.
The paper used local QWEN3-8B generation; the release uses the API backend as a
deployable replacement. Configuring an endpoint serving the same QWEN3-8B revision brings the
generation setup closer to the paper, but API-generated utterances are not
guaranteed to be bit-identical to the original local generations.

### CommNav policy

```bash
cd habitat-baselines
BASELINE_CKPT=/abs/path/to/baseline/ckpt.pth \
COMM_CKPT=/abs/path/to/comm_checkpoint.pth \
scripts/release/train_commnav.sh
```

This starts the paper's 70M-step fine-tuning stage and intentionally requires
`BASELINE_CKPT`; the trainer applies that checkpoint only when
`LOAD_RESUME_STATE_CONFIG=False`, which is the wrapper default. To continue an
already-created CommNav run, set `LOAD_RESUME_STATE_CONFIG=True`, omit
`BASELINE_CKPT`, and point `CHECKPOINT_DIR` at the existing run.

The training config uses `explore_reward=-1.0`, as saved in `ckpt.326` and
confirmed by the authors. The checkpoint was saved at 67,208,280 fine-tuning
steps; 70M is the target schedule, not this artifact's exact saved step.
New training output defaults to `checkpoints/training/comm_nav/` so it cannot
overwrite the selected policy artifact in `checkpoints/comm_nav/`.

### Evaluation

```bash
cd habitat-baselines
scripts/release/eval_commnav.sh
```

The evaluation wrapper uses the multi-human CommNav config, 400 episodes, and a
1200-step episode limit. Set `NUM_ENVIRONMENTS=12` for the paper evaluation
layout.

The wrapper defaults to `../checkpoints/comm_nav/commnav_policy.pth` and the selected
`comm_checkpoints/numeric/comm_numeric_mlp.pth`. Set `COMM_MODE=llm_text`
to select `comm_checkpoints/text/comm_text_bert.pth` while
keeping the same navigation policy. Absolute `EVAL_CKPT`, `COMM_CKPT`, and
`TEXT_COMM_CKPT` paths override these defaults. The evaluation reward defaults
to `EXPLORE_REWARD=1.0`, matching the original evaluation launcher.

## Checkpoint compatibility

- Numeric policy integration accepts the released MLP COMM weights as a raw
  state dictionary or under `state_dict` / `model_state_dict`. Uniform DDP
  `module.` prefixes are normalized automatically.
- Numeric dimensions are inferred from checkpoint tensors. The loader rejects
  non-3D outputs, non-MLP encoders, and layouts that do not contain the eight
  structured `x_h`, `x_t`, `x_l`, and `x_d` values.
- Numeric COMM runs on CPU by default to retain the original inference device
  and numerical behavior.
- Text checkpoints use the `model_state_dict` written by
  `communication_module_text_train.py`. `TEXT_COMM_ENCODER` must identify the
  same local encoder used during training, and `TEXT_MAX_LENGTH` must match its
  training value. New checkpoints record and validate these settings; legacy
  checkpoints without metadata remain supported through strict tensor loading.
- Checkpoints are loaded with PyTorch's restricted `weights_only=True` mode.
  This applies to COMM weights and visual-pretraining weights. Full Habitat
  legacy policy checkpoints can contain an OmegaConf configuration and use
  standard pickle loading in Habitat; only load trusted policy artifacts after
  verifying their checksum. The selected release navigation artifact omits that
  legacy configuration and also supports restricted loading. Evaluate it with
  the release wrapper's current config; it is not a training resume snapshot.
- Baseline-to-CommNav initialization matches shared parameter names and uses
  deterministic overlap copying for differently sized tensors. It
  starts optimizer and scheduler state fresh, while full resume/evaluation
  checkpoints require an exact policy state match.

## Config mapping

These are the main configs surfaced by the release wrappers:

| Release workflow | Default config |
| --- | --- |
| Baseline policy | `crowd_nav/plausible_navigation/train_baseline_release.yaml` |
| CommNav policy | `crowd_nav/plausible_navigation/train_commnav.yaml` |
| Evaluation | `crowd_nav/plausible_navigation/train_commnav.yaml` with evaluation overrides |

Machine-specific historical launchers are intentionally excluded from the
release. `scripts/release/` is the complete supported launcher surface.

## Reproducibility notes

- CrowdNav YAML checkpoint defaults are repository-relative, and release
  wrappers expose artifact paths without editing config files.
- Habitat wrappers use `SEED=100` by default. Both COMM trainers expose
  `--seed` and default to 42 for deterministic data splitting.
- The published navigation schedule is a 200M-step baseline followed by 70M
  CommNav fine-tuning steps, using 24 parallel training environments on four
  A100 GPUs. Evaluation uses 400 episodes across 12 unseen environments.
- Keep the exact command line, package versions, checkpoint hashes, dataset
  versions, and provider model identifier with each reported run.
- Hosted LLM output is not strictly reproducible across provider revisions,
  even with `temperature=0`. Preserve generated-text artifacts for exact COMML
  comparisons.
- Offline text-data collection and online COMML inference retain their
  historical prompts separately. Do not substitute one protocol for the other
  when comparing against existing generated-text artifacts.
