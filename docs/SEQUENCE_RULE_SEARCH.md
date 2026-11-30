# Bounded sequential conditional rule search

Phase 16 composes two conditional object actions. A first-stage candidate beam is ranked on demonstration fit; only the configured beam is composed with the action-rule family, limiting combinatorial growth. Sequence audits record exact matches, cell accuracy and evidence boundaries.

The search is deterministic but can be biased by beam pruning. It currently supports exactly two steps and makes no generalization claim.