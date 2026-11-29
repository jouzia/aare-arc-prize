# AARE Research Protocol

## Scope
Investigate ARC-style grid transformations and reasoning approaches with reproducible analyses and explicit evidence.

## Evidence levels
- **Hypothesis:** interpretation suggested by observations.
- **Demonstration-audited:** candidate solver reproduces every provided training output exactly.
- **Robustness-audited:** documented additional tests and false-positive analysis.
- **Validation evaluated:** evaluated on a designated validation set under the protocol.
- **Held-out evaluated:** final held-out evaluation performed without tuning on its results.

These labels are not interchangeable. Demonstration-perfect performance alone does not establish task-rule correctness or generalization.

## Development safeguards
1. Use training demonstrations to formulate rules.
2. Do not inspect held-out answers or solution files during rule development.
3. Avoid hardcoded coordinates or task-specific exceptions unless they are part of the explicit rule and independently justified.
4. Audit false positives as well as missed matches.
5. Compare predicted and expected grids cell-by-cell; report exactness and mismatch counts.
6. Preserve failed hypotheses and their results.
7. Record the data source, code version, seeds and environment for experiments.
8. Keep competition datasets out of this repository unless licensing and competition rules explicitly permit it.

## Task acceptance
A task rule must have a written hypothesis, solver, exact demonstration audit, error analysis, and clearly stated limitations before it is considered for the strategy library.

## Reporting
Report measured results only. Distinguish training fit from validation/held-out results. Do not claim broader generalization without evidence.
