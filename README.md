# CommNav: Communication-Enabled Social Navigation

Official repository for the IROS 2026 paper:

**Robots Ask the Way: Communication-Enabled Social Navigation**
Valentino Sacco*, Luca Scofano*, Indro Spinelli, Fabio Galasso
*Equal contribution

> This repository is currently under preparation. Code, configuration files, and generated communication data will be released soon.

## Overview

CommNav studies **Communication-enabled Social Navigation**, a setting where a robot actively asks nearby humans for information in order to locate a target individual in a multi-human environment.

Most social navigation methods focus on collision avoidance and trajectory adaptation. In contrast, CommNav treats humans not only as dynamic agents to navigate around, but also as potential sources of task-relevant information.

For example, when searching for a target person, the robot may query a nearby non-target human and receive cues such as:

* whether the target was seen,
* when the target was last seen,
* where the target was observed,
* the target's movement direction,
* the speaker's recent path.

These cues are used by a communication module, **COMM**, to estimate the target location and guide a mapless navigation policy.

## Main Contributions

* **CommNav**, a communication-enabled social navigation task where robots actively query humans for target-localization cues.
* **Habitat 3.0c**, an extension of Habitat 3.0 supporting multi-human communication-enabled navigation episodes.
* **COMM**, a communication module that maps sparse structured or language-based cues into target-location estimates.
* Experiments showing that communication improves target finding and episode success in multi-human navigation.
* A language-based evaluation showing robustness to colloquial human instructions collected from participants.

## Repository Status

This repository is not fully released yet.

Coming soon:

* training and evaluation code,
* Habitat 3.0c task configuration,
* COMM model implementation,
* generated communication data,
* pretrained/checkpoint instructions where applicable,
* scripts for reproducing the main paper results.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{sacco2026robots,
  title     = {Robots Ask the Way: Communication-Enabled Social Navigation},
  author    = {Sacco, Valentino and Scofano, Luca and Spinelli, Indro and Galasso, Fabio},
  booktitle = {IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2026}
}
```

## Contact

For questions, please contact:

* Valentino Sacco
* Luca Scofano

Repository maintained by the authors.
