# Task Registry

Maintain one record per analyzed task. Records should document:

- Task identifier
- Hypothesis and rule description
- Evidence and transformation examples (without copying full datasets)
- Solver location and version
- Exact demonstration audit result
- False positives and failure analysis
- Robustness tests
- Acceptance status and limitations

## Status vocabulary
- `hypothesis`
- `audit_pending`
- `demonstration_pass`
- `robustness_pending`
- `accepted`
- `rejected`

Acceptance is evidence-based and does not imply generalization to unseen ARC tasks.
