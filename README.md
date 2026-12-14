# AARE — Adaptive ARC Reasoning Engine

Research workspace for investigating generalization and structured reasoning on ARC-style grid transformation tasks.

> **Research status:** exploratory. Task-specific rules and strategies are provisional until they pass the documented audits. Training demonstration fit is not evidence of generalization.

## Research goals
- Build transparent, reproducible task analyses and candidate solvers.
- Audit candidate transformations against demonstrations before acceptance.
- Track task hypotheses, evidence, failure cases and acceptance status.
- Separate development, validation and held-out data; avoid leakage.
- Evaluate generalization, robustness and strategy selection.

## Repository structure
- `task_registry/`: task notes, statuses and evidence.
- `src/strategies/`: independently testable transformation strategies.
- `src/evaluation/`: auditing and comparison utilities.
- `experiments/`: experiment records, configurations and results.
- `notebooks/`: reproducible notebooks.
- `docs/`: research protocol and documentation.
- `data/`: documentation only; competition datasets are not committed.

## Research workflow
1. Observe training demonstrations and formulate a hypothesis.
2. Define a solver without consulting held-out answers.
3. Audit exact outputs on demonstrations.
4. Analyze failure cases and false positives.
5. Record evidence and limitations.
6. Only then consider strategy-library inclusion.
7. Evaluate generalization using the prescribed data split and protocol.

## Data
Do not commit ARC competition data, private data, credentials, or evaluation/solution files. Follow the competition's terms and use local/Kaggle data paths.

## Status
The research includes an ARC task casebook and ongoing candidate-rule audits. No candidate should be described as validated beyond the scope of its recorded tests.

## Version 1 baseline

The current Version 1 working baseline, evaluation protocol, recorded results, limitations, and release checklist are documented in [docs/V1_BASELINE.md](docs/V1_BASELINE.md). This is a research snapshot, not a formal release tag. The recorded 100-task run has low prediction coverage; see the baseline report for the full denominator and interpretation.

## License
Research code and documentation licensing is to be decided. ARC data and competition assets are not covered by any repository license unless explicitly authorized.
