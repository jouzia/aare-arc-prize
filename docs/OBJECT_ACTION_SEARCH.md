# Object action hypothesis search

Phase 14 adds a bounded family of component actions: retain selected components, erase them, or recolour them to one of ARC colours 1–9. Actions are paired with existing deterministic selectors and evaluated on explicitly supplied training demonstrations.

The search enumerates the selector/action cross-product and ranks candidates by exact demonstration matches, mean cell accuracy, and lexical rule identifier. It retains ties and records evidence as hypothesis/training_demonstrations.

This deliberately does not model movement, duplication, object completion, or relationally conditioned actions yet. Training-fit is not generalization evidence.