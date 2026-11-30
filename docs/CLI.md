# CLI

From the repository root:

```bash
python -m src.experiment_cli path/to/task.json strategies.identity --experiment-id baseline-001 --output baseline.json
```

The baseline identity strategy is for pipeline smoke-testing only, not a puzzle solver. CLI outputs metrics for training demonstrations and records test-input count without reading hidden test targets.


**Evidence integrity:** CLI execution does not automatically promote evidence status. Reports remain `hypothesis` until an explicit research audit justifies promotion. Passing training demonstrations is not, by itself, independent generalization evidence.

## Automated CLI integration test

`tests/test_cli.py` invokes the CLI as a subprocess on a synthetic task and verifies the saved report, training-run count, test-input count, and non-promoted evidence status. Run the test suite with `python -m unittest discover -s tests -v`.
