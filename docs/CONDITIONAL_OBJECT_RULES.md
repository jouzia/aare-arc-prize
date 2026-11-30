# Conditional object rules

Phase 15 introduces simple conditional candidates: object count exactly 1–4, more than one object, exactly one object, multiple object colours, or one colour among extracted objects. If a condition is met, a bounded selector/action is applied; otherwise the grid is preserved.

Candidates are audited against explicit demonstrations, record whether the condition fired, and retain hypothesis/training_demonstrations evidence labels. The condition family is intentionally narrow and does not establish causal or generalizable rules.