# Nested Discovery and Withheld-Case Assessment

`discover_and_validate` reruns bounded sequential rule discovery separately
inside each leave-one-demonstration-out fold. Candidate selection is based only
on the fold's training demonstrations; the withheld output is used only to
compute final fold metrics.

## API
```python
from src.nested_generalization import discover_and_validate
report = discover_and_validate(demonstrations, beam_width=1)
```

## Limitations
The search is restricted to the bounded two-step object-rule family. Search
ranking and candidate selection remain imperfect and this is not an estimate of
ARC competition test performance. With small demonstration sets, leave-one-out
metrics are noisy. The implementation chooses the top training-ranked
candidate per fold and does not use withheld outputs for candidate selection.
