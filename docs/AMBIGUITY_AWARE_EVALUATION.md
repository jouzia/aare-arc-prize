# Ambiguity-Aware Consensus Evaluation

This is a separate diagnostic protocol. It does not modify or replace the
original best-candidate evaluator or its existing reports.

## Decision rule

For each leave-one-demonstration-out fold:

1. Run candidate discovery on the discovery demonstrations only.
2. Retain candidates that exactly reproduce every discovery demonstration.
3. Apply each retained candidate to the held-out input.
4. Emit a prediction only if every retained candidate produces the identical
   grid. Otherwise abstain.
5. Read the held-out output only after the consensus/abstention decision and
   score the emitted prediction.

The held-out target is never used to rank, select, filter, or break ties among
candidate rules. It is used only for post-decision evaluation. Test inputs and
test targets are not accessed.

## Candidate search scope

The evaluator considers the existing object-sequence, grid-expansion, and
geometric-transform families. Object-sequence candidates are limited to the
returned bounded beam, configured by `--beam-width`; this is not an exhaustive
search of the full rule space. The report records family-level exact-fit counts,
candidate descriptions, per-candidate prediction fingerprints, consensus
counts, abstention reasons, and the beam width.

A single exact-fit candidate necessarily has a one-candidate consensus. This
should be interpreted cautiously: consensus measures agreement within the
returned candidate pool, not uniqueness across all possible ARC programs.

## Kaggle run

First run a small pilot, separately from the original 1,000-task report:

```python
%cd /kaggle/working/aare-arc-prize

!python -u -m src.ambiguity_aware_evaluation_cli \
    "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_training_challenges.json" \
    --limit-tasks 10 \
    --beam-width 12 \
    --output "/kaggle/working/aare-ambiguity-consensus-pilot-10.json"
```

Then inspect the JSON report before deciding whether to run a larger sample.
Do not overwrite `aare-combined-full-1000.json` or compare results as though
the protocols were identical.

## Interpretation

Report at least:
- fold count and task count;
- consensus acceptance and abstention counts;
- held-out exact count/rate across all folds;
- conditional exactness among emitted predictions;
- consensus candidate counts by family;
- unique prediction counts and abstention reasons;
- beam width and the bounded-candidate-pool limitation.

This remains `hypothesis_validation` on ARC training demonstrations. It is
not competition test-set performance or evidence of general ARC competence.
