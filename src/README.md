# Source code

Suggested modules:

- `strategies/`: isolated, composable grid transformations.
- `evaluation/`: exact-output audits, metrics and error diagnostics.
- `reasoning/`: rule inference and strategy-selection experiments.

Each strategy should expose a clear interface, include tests, avoid task-specific coordinate hacks, and document assumptions. Keep research scripts separate from production-quality reusable code.
