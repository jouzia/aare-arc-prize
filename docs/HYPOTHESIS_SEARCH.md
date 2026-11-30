# Composable hypothesis search

`src/hypothesis.py` provides an explicit representation of transform sequences,
a bounded deterministic generator, demonstration-only auditing and a ranking
routine.

## Scope

- Candidate operators are parameter-free geometric transformations.
- Sequences are generated up to a maximum depth of three; the default search
  depth is two.
- Audit accepts only the demonstration pairs supplied by the caller.
- Candidates are ranked by number of exact demonstrations, mean cell accuracy,
  then shorter complexity and lexical name for deterministic tie breaking.
- Reports retain `hypothesis` evidence status and
  `training_demonstrations` split. Ranking is not rule certification.
- Search space grows exponentially; depth-three search is intentionally an
  explicit opt-in.

## Example

```python
from src.hypothesis import search_hypotheses

demos = [
    {"input": [[1, 2], [3, 4]], "output": [[3, 1], [4, 2]]}
]
for result in search_hypotheses(demos, max_depth=1)[:5]:
    print(result["hypothesis"], result["all_exact"])
```

This baseline is not intended to solve arbitrary ARC tasks. It is a controlled,
inspectable test bed for studying hypothesis composition, search cost,
ambiguity, and overfitting. It does not use test inputs or outputs.
