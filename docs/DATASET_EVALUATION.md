# Dataset-Level Evaluation

Use the dataset evaluator on a local directory containing ARC **training task**
JSON files. It uses each file's `train` demonstrations only; test inputs and
test outputs are not included in rule discovery or scoring.

## Run

```powershell
python -m src.dataset_evaluation_cli "C:\\path\\to\\ARC\\training" --limit-tasks 10 --beam-width 1 --output results\\aare-training-eval.json
```

Omit `--limit-tasks` to process all sorted JSON files. Start with a small limit:
the bounded search evaluates hundreds of primitive candidates and a composed
beam per fold, so runtime grows with task and demonstration counts.

## Interpretation

Reports include task-level nested leave-one-demonstration-out folds, exact-match
rate, cell accuracy, skipped tasks, and explicit evidence/data-scope labels.
This is an internal training-demonstration diagnostic. It is not competition
validation performance and must not be described as test-set accuracy.

The evaluator intentionally fails fast on malformed task files. Use a directory
containing only the intended training split, not a mixed validation/test folder.
