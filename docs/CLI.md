# CLI

From the repository root:

```bash
python -m src.experiment_cli path/to/task.json strategies.identity --experiment-id baseline-001 --output baseline.json
```

The baseline identity strategy is for pipeline smoke-testing only, not a puzzle solver. CLI outputs metrics for training demonstrations and records test-input count without reading hidden test targets.
