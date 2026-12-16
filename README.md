# AARE — Adaptive ARC Reasoning Engine

**AARE** is a research framework for rule discovery and composable strategy evaluation on ARC-style abstract visual reasoning tasks. Its central methodological principle is verification before prediction: a candidate transformation must reproduce every discovery demonstration exactly before it can be accepted for a held-out prediction.

[![Research publication](https://img.shields.io/badge/Zenodo-publication-blue)](https://doi.org/10.5281/zenodo.25223841)
[![Manuscript DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25223841.svg)](https://doi.org/10.5281/zenodo.25223841)
[![License: MIT](https://img.shields.io/badge/Code%20license-MIT-green.svg)](LICENSE)

> **Research status:** this repository contains the evolving software implementation and experimental workspace. Published manuscript results, subsequent implementation experiments, and any future benchmark reruns are distinct evidence sets; do not combine their metrics unless the protocol, task sample, code revision, and configuration are identical.

## Published research

The Version 1.0.0 research manuscript is published on Zenodo:

**Adaptive ARC Reasoning Engine (AARE): A Verification-First, Leakage-Controlled Framework for Rule Discovery and Composable Strategy Evaluation on ARC-AGI-2**

- **Author:** Shaik Jouzia Afreen H (Project leader)
- **Published:** 15 December 2026
- **Version:** 1.0.0
- **DOI:** [10.5281/zenodo.25223841](https://doi.org/10.5281/zenodo.25223841)
- **Concept DOI (all versions):** [10.5281/zenodo.25223840](https://doi.org/10.5281/zenodo.25223840)
- **Manuscript license:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- **Record:** [View the Zenodo publication and download the full manuscript](https://zenodo.org/records/25223841)

### Published study at a glance

The manuscript establishes a deterministic task-level protocol over the 1,000-task ARC-AGI-2 public training corpus. It quarantines 15 tasks examined during exploratory rule discovery and uses a 60% development, 20% validation, and 20% held-out evaluation split with random seed 42.

On the 591-task development partition, the reported 17-operator baseline library produced:

| Published measure | Result |
|---|---:|
| Task-strategy evaluations | 10,047 |
| Development tasks with exact demonstration-level verification | 9 |
| Union coverage on development partition | 1.52% |
| Interface reproducibility parity | 100% |

The manuscript reports these results as a transparent empirical baseline, not as a claim of broad ARC-AGI-2 task-solving capability. The low coverage is a central finding and motivates further work on object-centric program synthesis, structural strategy routing, dynamic color handling, and multi-object relational reasoning.

For the complete methodology, operator definitions, diagnostics, limitations, and experimental details, use the [published manuscript](https://doi.org/10.5281/zenodo.25223841).

## Related research artifacts

- **Software repository:** [https://github.com/jouzia/aare-arc-prize](https://github.com/jouzia/aare-arc-prize)
- **Dataset audit and baseline notebook:** [AARE-01 — Dataset Audit and Baseline on Kaggle](https://www.kaggle.com/code/shaikjouziaafreenh/aare-01-dataset-audit-and-baseline)
- **Author profile:** [https://github.com/jouzia](https://github.com/jouzia)

The Zenodo record describes the software repository and Kaggle notebook as related research resources. The manuscript DOI identifies the publication; it is not a software-release DOI.

## Repository research goals

- Build transparent, reproducible task analyses and candidate solvers.
- Audit candidate transformations against demonstrations before acceptance.
- Track task hypotheses, evidence, failure cases, and acceptance status.
- Separate development, validation, and held-out data to reduce leakage.
- Evaluate generalization, robustness, ambiguity, and strategy selection.
- Preserve explicit abstention when evidence is insufficient.

## Verification-first evaluation principles

1. Form a candidate rule using permitted discovery demonstrations.
2. Require exact grid-shape and cell-value agreement across every discovery demonstration.
3. Reject candidates that fail the exact-fit requirement.
4. Keep held-out targets out of candidate discovery, ranking, and selection.
5. Record abstentions explicitly rather than converting unsupported hypotheses into predictions.
6. Report coverage and conditional exactness separately, with denominators.
7. Preserve task splits, seeds, configurations, software revisions, logs, and data-access checks.

A perfect score among a small number of accepted predictions is not equivalent to high overall task accuracy. All reported results must include their evaluation denominator and coverage.

## Repository structure

- `task_registry/`: task notes, statuses, and evidence.
- `src/strategies/`: independently testable transformation strategies.
- `src/evaluation/`: auditing and comparison utilities.
- `experiments/`: experiment records, configurations, and results.
- `notebooks/`: reproducible notebooks.
- `docs/`: research protocol and technical documentation.
- `data/`: documentation only; competition datasets are not committed.

Consult [docs/V1_BASELINE.md](docs/V1_BASELINE.md) for the current working baseline, bounded-search configuration, recorded software verification, the separate 100-task experiment, limitations, and release checklist.

## Experimental evidence: keep protocols separate

There are multiple stages of AARE research. Their results must not be conflated:

- **Published Version 1.0.0 manuscript:** the 1,000-task corpus audit, quarantined exploratory tasks, 60/20/20 task-level split, and 17-operator baseline described above.
- **Subsequent working-branch experiment:** the separate 100-task, beam-width-12 evaluation documented in [docs/V1_BASELINE.md](docs/V1_BASELINE.md). Its previously recorded result predates the abstention-scoring correction and is explicitly marked as requiring a fresh rerun on the corrected release candidate.

The 1.52% development-partition union coverage in the manuscript and the 2.23% accepted-prediction rate in the separate 100-task experiment use different experimental definitions and denominators. They are not directly comparable.

## Data use and leakage controls

Do not commit ARC competition datasets, private data, credentials, or evaluation/solution files. Use permitted local or Kaggle data paths and follow the applicable dataset and competition terms. Do not inspect or use hidden test targets. Keep exploratory tasks quarantined from confirmatory evaluation and document any changes to the task split or protocol.

The repository's MIT license applies to the repository code and documentation authored for this project. It does **not** grant rights to ARC-AGI-2 datasets, competition assets, third-party code, or other materials whose rights are held by their respective owners. The manuscript is separately licensed under CC BY 4.0.

## Reproducibility

For every new reported experiment, record at minimum:

- exact Git commit SHA and working-tree state;
- dataset source/version and task identifiers or split manifest;
- random seed and split procedure;
- strategy/operator set and all search limits;
- environment and dependency versions;
- full command or notebook execution path;
- machine-readable outputs and logs;
- task/fold denominators, coverage, exactness, and abstention counts;
- evidence that held-out/test targets were not accessed.

Passing unit tests verifies the tested software behavior; it does not establish benchmark competitiveness or generalization beyond the evaluated sample.

## Citation

If this project or the published study informs your work, cite the Version 1.0.0 manuscript:

> Shaik Jouzia Afreen H. (2026). *Adaptive ARC Reasoning Engine (AARE): A Verification-First, Leakage-Controlled Framework for Rule Discovery and Composable Strategy Evaluation on ARC-AGI-2* (Version 1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25223841

For citations that should always resolve to the latest version of the record, use the [concept DOI](https://doi.org/10.5281/zenodo.25223840).

## License

- **Repository code and project-authored documentation:** [MIT License](LICENSE).
- **Published manuscript:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as stated in the Zenodo record.
- **ARC-AGI-2 data and third-party assets:** remain subject to their own licenses and terms; they are not relicensed by this repository.

## Maintainer

**Shaik Jouzia Afreen H** — Project leader  
GitHub: [@jouzia](https://github.com/jouzia)
