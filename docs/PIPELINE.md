# AARE Pipeline

1. Load one task JSON using `task_io.load_task_json`.
2. Validate training and test grids.
3. Develop a candidate strategy using training demonstrations only.
4. Run predictions with `runner.run_case`.
5. Record metrics and false positives.
6. Store a structured experiment record.
7. Do not use hidden competition test targets; the adapter accepts test inputs without requiring outputs.

The framework is intentionally task-file agnostic and does not download datasets.
