# CommNav

Code and release artifacts for:

**Robots Ask the Way: Communication-Enabled Social Navigation**

Valentino Sacco\*, Luca Scofano\*, Indro Spinelli, Fabio Galasso

\* Equal contribution.

Accepted at **IROS 2026**

This repository contains the CommNav extensions we built on top of the Habitat
stack to study communication-enabled social navigation in multi-human indoor
environments. The release is organized around the public code, the CommNav
training/evaluation configs, and pretrained communication and navigation
checkpoints.

## Repository layout

This codebase follows the upstream Habitat project structure:

- `habitat-lab/`
  - Task definitions, sensors, environment changes, and benchmark configs.
- `habitat-baselines/`
  - RL training code, CommNav policy integration, communication-module
    training scripts, and paper-specific configs.
- `habitat-hitl/`
  - Human-in-the-loop tooling inherited from Habitat.

The main CommNav-specific implementation lives in:

- `habitat-lab/habitat/tasks/rearrange/multi_agent_sensors.py`
- `habitat-lab/habitat/config/benchmark/multi_agent/`
- `habitat-baselines/habitat_baselines/config/crowd_nav/`
- `habitat-baselines/habitat_baselines/rl/ppo/`

The main release-facing experiment entrypoints live in:

- `habitat-baselines/scripts/release/`
- `habitat-baselines/EXPERIMENTS.md`

## Installation

The repository is easiest to work with in an isolated virtual environment.
Habitat-Sim must still be installed separately using a version compatible with
your platform and Python interpreter.

```bash
git clone https://github.com/s4b3/commnav.git
cd commnav

python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

pip install -e habitat-lab
pip install -e habitat-baselines
pip install -r habitat-baselines/requirements-commnav.txt
```

Notes:

- The original project used Python 3.9. The isolated checkpoint tests also pass
  on Python 3.10. Python 3.11+ is unsupported by this fork's inherited dataclass
  configs. Use an interpreter supported by your `habitat-sim` build.
- Dataset download and Habitat-Sim installation are not bundled here.
- Some communication-module scripts expect local Hugging Face model weights
  when `local_files_only=True` is enabled.
- The hosted LLM path is optional and disabled by default. Enabling it requires
  an API key in an environment variable; credentials are never stored in config.

## CommNav overview

CommNav extends Habitat social navigation with:

- multi-human scenarios in which only one human is the final target;
- communication-triggered observations when the robot approaches a bystander;
- a communication module (COMM) that predicts the target location from either
  structured cues or natural-language responses;
- training and evaluation configs for the communication-enabled task.

The paper describes the communication state as:

- `x_h`: whether the speaker has seen the target;
- `x_t`: how long ago the target was seen;
- `x_l`: last known target location;
- `x_d`: target motion direction;
- `x_p`: the speaker trajectory history.

In the released code, the communication sensor logic is implemented in
`habitat-lab/habitat/tasks/rearrange/multi_agent_sensors.py`, and the COMM
policy integration is handled in
`habitat-baselines/habitat_baselines/rl/ppo/`.

## Public release scope

This public release is centered on:

1. The CommNav task and policy implementation.
2. The Habitat configs used for baseline and communication-enabled runs.
3. The communication-module training code.
4. The pretrained numeric COMM, text COMM, and shared navigation checkpoints.

The human-study analysis bundle is intentionally not part of the public release
surface in this repository version.

## Reproducibility and experiment entrypoints

The original machine-specific cluster launchers have been removed. The
supported public entrypoints are the small, parameterized wrappers under
`habitat-baselines/scripts/release/`.

Those wrappers:

- use repository-relative defaults instead of machine-specific paths;
- expose the main checkpoints, output folders, and config choices as
  environment variables;
- document a minimal set of train/eval paths for the proposed model.

See `habitat-baselines/EXPERIMENTS.md` for the experiment matrix, required
artifacts, expected folder structure, and example commands.

## Checkpoints and data

Three selected checkpoints are distributed through GitHub Releases: the shared navigation
policy `commnav_policy.pth`, the numeric MLP COMM module, and the larger BERT text COMM
module. **COMM and COMM_L use the same navigation policy**; each communication
module supplies its predicted 3D target coordinate to that policy.

Download the versioned checkpoint assets into the expected local directories:

```bash
python scripts/download_checkpoints.py
shasum -a 256 -c ARTIFACTS.sha256
```

The downloader verifies each file against the SHA-256 hashes committed with
the code. The files can also be downloaded from the
[v1.0.0 release](https://github.com/s4b3/commnav/releases/tag/v1.0.0).

Checkpoint tests cover CPU loading, communication processing, and synthetic
policy inference. Full Habitat-Sim evaluation has not been validated after the
release refactor. Habitat datasets and simulator assets are required for
navigation runs. See `habitat-baselines/EXPERIMENTS.md` for workflow inputs and
example commands.

Checkpoint tests can run without Habitat-Sim, datasets, or an LLM API:

```bash
python3.10 -m venv .venv-checkpoints
.venv-checkpoints/bin/python -m pip install -r requirements-checkpoints.txt
.venv-checkpoints/bin/python -m pytest -q test/test_release_checkpoints.py
```

These test real model tensors and synthetic forward passes; they do not measure
navigation performance or establish full simulator reproducibility.

## Citation

If you use this repository, please cite:

```bibtex
@inproceedings{sacco2026robots,
  title     = {Robots Ask the Way: Communication-Enabled Social Navigation},
  author    = {Valentino Sacco and Luca Scofano and Indro Spinelli and Fabio Galasso},
  booktitle = {IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2026},
  note      = {Accepted}
}
```

If you rely on the Habitat platform itself, please also cite the relevant
Habitat papers listed in the upstream documentation.

## Acknowledgements

This project builds directly on the AI Habitat ecosystem. The upstream Habitat
license and notices remain in place for the inherited components.

## Release and contributions

This code was refactored before release to favor readability and
reproducibility while preserving the paper's model and data flow. If you
encounter an issue while using the repository, we encourage you to open a
GitHub issue or pull request and contribute to its continued improvement.
Thank you for reading our work and for advancing the research field with your
insights.
