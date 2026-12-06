# Dataset-Level Evaluation

The evaluator accepts three input formats:

1. A directory containing individual ARC task JSON files.
2. An official ARC competition JSON file mapping task IDs to task records, such as arc-agi_training_challenges.json.
3. A single task JSON file with a top-level train array.

Only each task's train demonstrations are accessed, validated, and passed to
nested discovery. The evaluator does not inspect task test inputs or outputs.
The official competition file is parsed as JSON, but the evaluator reads only
the train member of each task record.

## Kaggle: ARC-AGI-2 training challenges

```python
%cd /kaggle/working
!git clone https://github.com/jouzia/aare-arc-prize.git
%cd /kaggle/working/aare-arc-prize

!python -m src.dataset_evaluation_cli \
    "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_training_challenges.json" \
    --limit-tasks 10 \
    --beam-width 1 \
    --output "/kaggle/working/aare-training-eval.json"
```

If the repository is already cloned, skip the git clone cell and change to
the existing repository directory. Confirm the input file exists first:

```python
from pathlib import Path
p = Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_training_challenges.json")
print("Training challenges file available:", p.is_file())
```

## Local directory usage

```powershell
python -m src.dataset_evaluation_cli "C:\\path\\to\\ARC\\training" --limit-tasks 10 --beam-width 1 --output results\\aare-training-eval.json
```

Omit --limit-tasks to process all sorted task records. Start with a small
limit: bounded search evaluates hundreds of primitive candidates and a
composed beam per fold, so runtime grows with task and demonstration counts.

## Interpretation

Reports include task-level nested leave-one-demonstration-out folds,
exact-match rate, cell accuracy, skipped tasks, and explicit evidence/data-scope
labels. This is an internal training-demonstration diagnostic. It is not
competition validation performance and must not be described as test-set
accuracy.

The evaluator fails fast on malformed training demonstrations. A valid
candidate or held-out prediction with dimensions different from the target
is recorded as a failed hypothesis (zero cell accuracy for that demonstration)
and does not abort the remaining candidates, folds, or dataset evaluation. Test record contents are
not accessed by this evaluator.


## Search diagnostics

Each fold now records the configured `beam_width` and search diagnostics:
single-step candidate count, first-stage retained count, two-step composition
count, exact-fitting compositions before final truncation, and exact-fitting
candidates returned to nested validation. The top-level report also records
`beam_width`, so runs can be compared without relying on notebook cell labels.

Use a small task limit and a moderate beam width while diagnosing search:

```python
!python -u -m src.dataset_evaluation_cli \
    "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_training_challenges.json" \
    --limit-tasks 2 \
    --beam-width 4 \
    --output "/kaggle/working/aare-search-diagnostics-beam4.json"
```

The diagnostic counts describe the current bounded two-step rule family only.
They do not establish that no valid ARC rule exists outside that family.


## Input/output dimension diagnostics

Each candidate audit records the input and target dimensions for every
training demonstration and counts demonstrations where the candidate's
prediction dimensions differ from the target. Fold-level search diagnostics
surface the best-ranked candidate's dimension-mismatch count and the
demonstration input/output shapes. This helps distinguish a missing rule
family for dimension-changing tasks from ordinary candidate-ranking failures.
