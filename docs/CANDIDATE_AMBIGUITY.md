# Candidate Ambiguity Diagnostics

`analyze_candidate_ambiguity` describes ties, distinct retained sequences,
score gaps, and a transparent sequence-complexity proxy.

```python
from src.ambiguity import analyze_candidate_ambiguity
diagnostics = analyze_candidate_ambiguity(candidates)
```

These diagnostics are descriptive only: the candidate set is supplied by the
caller and may be a truncated beam. Tie counts and score gaps must not be
interpreted as probabilities or confidence. Complexity is a simple count-based
proxy, not a validated measure of cognitive or program complexity.
