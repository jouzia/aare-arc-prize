# Candidate object-selection rules

Phase 13 enumerates a small selector family over input objects: largest/smallest, topmost/bottommost, leftmost/rightmost, and colours whose component-count frequency is most/least common. Selected components are reconstructed on the original grid, with unselected cells replaced by the configured background.

Selectors retain ties. Audits compare the reconstructed output to explicitly supplied training outputs and report exactness and cell accuracy. Search ranks candidates by demonstration exact matches, mean accuracy, then deterministic rule name.

This intentionally narrow rule family is a baseline and can fail many ARC tasks. A perfect fit on demonstrations is only hypothesis evidence; this module does not use hidden targets or claim generalization.
