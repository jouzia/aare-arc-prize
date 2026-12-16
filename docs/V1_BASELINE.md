# AARE-ARC-PRIZE — Version 1 Technical Baseline

> **Status:** validated working baseline; not yet a tagged or formally released version.  
> **Repository:** [jouzia/aare-arc-prize](https://github.com/jouzia/aare-arc-prize)  
> **Working branch:** `experiment/ambiguity-consensus`

## 1. Overview

AARE (Adaptive ARC Reasoning Engine) is a bounded, ambiguity-aware rule-discovery and evaluation framework for ARC-style grid transformation tasks. It searches a constrained hypothesis space using training demonstrations, checks candidate transformations against discovery demonstrations, and evaluates generalization on held-out training demonstrations.

The evaluator is designed to abstain when the evidence does not support an eligible candidate. The central design objective is conservative, auditable prediction—not maximizing coverage by accepting weak hypotheses.

## 2. Design principles

- **Exact-fit evidence:** a candidate must exactly reproduce every discovery demonstration used for its selection.
- **Explicit abstention:** insufficient evidence is reported as an abstention, not silently converted into a prediction.
- **Bounded search:** candidate families, beam width, and composition depth are explicit.
- **Nested validation:** one training demonstration is held out while the remaining demonstrations are used for discovery and candidate selection.
- **Data separation:** ARC test inputs and test targets are not used by this evaluation protocol.
- **Honest metrics:** report accepted-prediction coverage, abstentions, conditional exactness, and overall exact predictions separately.

## 3. Implemented rule families and system components

The working baseline includes the following component families:

1. Identity transformations.
2. Geometric transformations.
3. Grid expansion rules.
4. Object extraction and selection.
5. Conditional object actions.
6. Bounded two-step conditional object-rule composition.
7. Ambiguity-aware candidate evaluation and consensus handling.
8. Nested held-out demonstration evaluation, dataset aggregation, diagnostics, and command-line execution.

This list describes the implemented framework at a functional level. It does not imply exhaustive coverage of all ARC transformations.

## 4. Bounded sequence search

The recorded sequence-search configuration uses:

| Search parameter | Value |
|---|---:|
| Conditions | 8 |
| Selectors | 8 |
| Actions | 11 |
| One-step combinations | 8 × 8 × 11 = 704 |
| Default first-stage beam width | 12 |
| Two-step compositions at beam width 12 | 12 × 704 = 8,448 |
| Maximum composition depth | 2 |

The search is bounded hypothesis generation, not exhaustive enumeration of the ARC rule space. Increasing the search budget can increase compute cost and should be evaluated with controlled experiments.

## 5. Evaluation protocol and data boundaries

For each held-out training demonstration:

1. Use the remaining training demonstrations as discovery demonstrations.
2. Generate candidates within the configured bounded search space.
3. Require exact agreement with all discovery demonstrations for candidate eligibility.
4. Resolve candidate ambiguity using the evaluator's acceptance/consensus rules.
5. Apply an accepted candidate to the held-out input.
6. Compare the resulting prediction with the held-out target for scoring only.

The held-out target must not influence candidate discovery, candidate selection, or consensus. The recorded 100-task run reported:

- `test_inputs_accessed = false`
- `test_targets_accessed = false`

These flags are run-level integrity assertions. They should be preserved and independently checked for future evaluation runs.

## 6. Software verification recorded for this baseline

The latest user-provided verification output for the working tree reported:

| Check | Result |
|---|---|
| Automated test suite | 149 tests passed |
| Test runtime | 2.072 seconds |
| `python -m py_compile src/sequence_rules.py` | Passed |
| Reload of `src.sequence_rules` | Passed |

The release-candidate code commit `d23e791efa8b05246e40e92bcd06fcfe2b3ea3a4` was checked by GitHub Actions on Python 3.12. The clean CI run compiled `src` and `tests`, passed all 149 unit tests in 2.089 seconds, and passed `git diff --check HEAD^ HEAD`. The evaluator reports a separate `prediction_scored` flag: abstained folds have null accuracy and mismatch count, and mean accuracy is computed only over scored predictions.

## 7. Recorded 100-task evaluation (beam width 12)

The previously recorded 100-task run (performed before the scoring-accounting correction in commit `d23e791`) recorded the following prediction results. The correction changes score aggregation for abstentions, not candidate generation or prediction acceptance. The full 100-task run must still be repeated on the release-candidate commit before a formal tag is created:

| Metric | Result |
|---|---:|
| Tasks evaluated | 100 |
| Tasks skipped | 0 |
| Held-out folds | 314 |
| Accepted consensus predictions | 7 |
| Abstentions | 307 |
| Exact held-out predictions | 7 |
| Folds with a scored prediction | 7 |
| Mean accuracy among scored predictions | 100% (7 scored folds) |
| Accepted-prediction rate | 7 / 314 = 2.23% |
| Conditional exactness | 7 / 7 = 100% |
| Overall exact-prediction rate | 7 / 314 = 2.23% |
| ARC test inputs accessed | false |
| ARC test targets accessed | false |

All 307 abstentions in this run were attributed to the absence of a returned candidate that exactly fit all discovery demonstrations. Abstained folds are not assigned an accuracy or mismatch count; they are excluded from mean accuracy, while remaining non-exact in the overall exact-prediction rate. The seven accepted folds came from grid expansion: two `checkerboard_tile` predictions for task `00576224` and five `masked_self_tile` predictions for task `007bbfb7`.

### Interpretation

The accepted predictions were exact in this run, but the acceptance rate was only 2.23%. The 100% conditional exactness figure has a denominator of seven accepted predictions; it is not 100% task accuracy and does not establish broad ARC-AGI-2 performance. Coverage is the principal limitation demonstrated by this run.

Do not combine these figures with other runs that used different task counts, configurations, or evaluation protocols.

## 8. Limitations

- Prediction coverage is low in the recorded 100-task run.
- The rule grammar and maximum composition depth constrain which transformations can be discovered.
- Results apply only to the stated run, task sample, implementation, and configuration.
- Passing unit tests verifies tested software behavior; it does not establish benchmark competitiveness.
- No claim is made about hidden ARC test-set performance.
- The current document does not claim a formal release tag.

## 9. Reproducibility and release checklist

Before publishing a formal Version 1 release:

- [ ] Record the exact release-candidate commit SHA.
- [ ] Re-run all tests from a clean checkout and preserve complete output.
- [ ] Re-run the 100-task evaluation using the exact recorded configuration on commit `d23e791efa8b05246e40e92bcd06fcfe2b3ea3a4`.
- [ ] Preserve the machine-readable evaluation outputs, logs, seeds, and environment/dependency versions.
- [ ] Verify test-data access flags remain false.
- [ ] Run `git diff --check` and inspect `git status`.
- [ ] Review this report against the exact source and results at the release commit.
- [ ] Confirm the CI workflow passes on the release-candidate commit.
- [ ] Create a Version 1 tag only after the above checks are complete.

## 10. Publication note

This file documents the Version 1 working baseline. It should be treated as a research snapshot until the reproducibility checklist is complete and a release commit/tag has been created. The companion Word report is `V1_BASELINE_REPORT.docx`.
