# Demonstration-Level Generalization Assessment

AARE now includes a controlled leave-one-demonstration-out (LOO) assessment for
fixed sequential rule hypotheses.

## Protocol

- Requires at least two demonstrations.
- Each fold withholds one demonstration and reports the remaining demonstrations
  separately as the training fold.
- The supplied sequence is evaluated independently on both portions.
- Aggregates withheld exact-match rate, accuracy, mismatch counts, and training
  consistency across folds.
- Labels results as `hypothesis_validation`, not test or competition performance.

## API

```python
from src.generalization import leave_one_out_sequence

report = leave_one_out_sequence(sequence, demonstrations)
```

The sequence is supplied by the caller. This function does not search for or
modify the sequence, and callers must not use withheld outputs to construct it.
For rigorous candidate discovery, rule construction must be repeated using only
the training fold before the withheld case is evaluated; this API assesses a
fixed hypothesis and is not a complete nested discovery pipeline.

LOO on a small ARC demonstration set is a diagnostic, not a reliable estimate of
unseen-task performance. Fold results and aggregate metrics must be reported
transparently.
