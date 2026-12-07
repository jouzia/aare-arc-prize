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

The diagnostic counts describe the bounded object-action sequence search. They do
not establish that no valid ARC rule exists outside that family.


## Input/output dimension diagnostics

Each candidate audit records the input and target dimensions for every
training demonstration and counts demonstrations where the candidate's
prediction dimensions differ from the target. Fold-level search diagnostics
surface the best-ranked candidate's dimension-mismatch count and the
demonstration input/output shapes. This helps distinguish a missing rule
family for dimension-changing tasks from ordinary candidate-ranking failures.


## Additional nested discovery families

Nested discovery compares three bounded candidate families: conditional
object-action sequences, geometric transformations, and grid expansion.

The geometric family reuses the parameter-free operators in
`src/hypothesis.py`: identity, horizontal/vertical reflections, rotations, and
compositions up to depth two. It is audited independently on each fold's
training demonstrations and is accepted only on an exact fit across all of
them. Dimension-mismatched predictions are recorded as failed hypotheses
rather than aborting the search.

The expansion family includes:

- rectangular repetition of the input grid;
- checkerboard tiling and row-/column-striped tiling with alternating
  horizontal/vertical reflection or half-turn;
- masked self-tiling, where each non-background input cell activates a tile
  containing a copy of the input grid.

The row and column repetition factors are inferred from the dimensions of the
training input/output pairs. Candidate rules are audited only against the
training demonstrations in each fold. A rule is applied to the held-out input
only when it exactly fits every training-fold demonstration.

Fold reports include `selected_rule` to identify the selected hypothesis
family and its parameters. The legacy `selected_sequence` field remains populated for object-action
sequences and is null for grid-expansion and geometric-transform rules.
Search diagnostics include the original sequence-search diagnostics,
grid-expansion candidate counts, and geometric-transform candidate counts,
plus the selected candidate's exact-fit, accuracy, and dimension-mismatch
metrics.

These operators are a bounded hypothesis family, not a complete ARC solver.
The geometric family is likewise deliberately limited to short compositions
of the listed global transforms. Exact fit on training demonstrations is
necessary for acceptance but does not guarantee generalization.


## Geometric-only full-training audit

Before running the complete three-family evaluator, use the lightweight
geometric-only audit to measure whether the bounded transform family is
applicable anywhere in the training set. It performs nested leave-one-demo-out
discovery for identity, reflections, rotations, and compositions up to depth
two. Each fold uses only its remaining training demonstrations; an accepted
transform is applied to the withheld demonstration and scored separately.

This audit deliberately does not run the more expensive object-action
composition search or grid-expansion search. It is a diagnostic for geometric
coverage, not a replacement for the full evaluator and not a competition
test-set score.

Kaggle command (all task records in the official training-challenges file):

```python
!python -u -m src.geometric_dataset_audit_cli \
    "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_training_challenges.json" \
    --output "/kaggle/working/aare-geometric-training-audit.json"
```

The JSON report gives per-task and per-fold geometric candidate acceptance,
selected transform, withheld-demo exact match, and explicit evidence-scope
flags. Do not use task-level shortlist selection as an unbiased estimate of
general ARC performance; report the fold-wise protocol and all evaluated
training tasks.

Each accepted fold also records every discovery-exact candidate and its
report-only score on the withheld demonstration. A SHA-256 fingerprint of each
candidate's predicted grid is included as `held_out_prediction_sha256`, allowing
direct comparison of prediction identity without duplicating full grids in the
report. Matching fingerprints indicate identical canonical JSON grid
representations; differing fingerprints indicate different predictions.
The selected candidate remains the first candidate under the pre-existing
discovery-only ranking; withheld-demo outcomes and fingerprints never affect
candidate selection. Compare `geometric_exact_fit_count` with
`held_out_exact_fit_candidate_count` to identify folds where exact-fit
alternatives disagree on exactness. These alternative scores and fingerprints
are diagnostics, not a selection or tuning signal.

### Recorded geometric audit result

A full ARC-AGI-2 training-challenges run evaluated 1,000 tasks and 3,232
nested folds. The geometric family was accepted in 24 folds (0.743% coverage);
23 of those 24 accepted predictions were exact on their withheld training
demonstrations (95.8% conditional exactness). This is a high-precision,
low-coverage result for this bounded hypothesis family, not an estimate of
overall ARC solver accuracy.

A subsequent fingerprint audit of those 24 accepted folds found exactly one
distinct candidate-prediction fingerprint in every fold: all discovery-exact
alternatives produced identical canonical JSON prediction grids on the
withheld demonstration (24/24 folds). Thus the observed multiple hypotheses
are representationally different descriptions of the same prediction on these
audited examples. This does not establish equivalence on unseen tasks or inputs.

The run reported `evidence_status="hypothesis_validation"`,
`validation_protocol="geometric_only_nested_discovery_leave_one_out"`,
`data_scope="training_demonstrations_only"`,
`test_inputs_accessed=false`, and `test_targets_accessed=false`.
The result should be reproduced from the recorded CLI and source revision
before being treated as a release-grade benchmark.
