"""Descriptive diagnostics for ambiguity among retained search candidates.

Diagnostics operate only on the candidate list supplied (typically a bounded
beam) and do not claim exhaustive search-space coverage.
"""
def _score(candidate):
    return (candidate.get("exact_demonstrations", 0), candidate.get("mean_accuracy", 0.0))


def sequence_complexity(sequence):
    """Transparent descriptive complexity proxy, not a learned prior."""
    if not sequence:
        return 0
    return len(sequence) + len({step.get("condition") for step in sequence}) + len(
        {step.get("selector") for step in sequence}) + len(
        {step.get("action") for step in sequence})


def analyze_candidate_ambiguity(candidates):
    if not candidates:
        raise ValueError("Candidates must be nonempty")
    ordered = sorted(candidates, key=lambda c: (-_score(c)[0], -_score(c)[1],
                                                repr(c.get("sequence", []))))
    best = _score(ordered[0])
    tied = [c for c in ordered if _score(c) == best]
    unique_sequences = {repr(c.get("sequence", [])) for c in ordered}
    return {
        "candidate_count": len(ordered),
        "best_exact_demonstrations": best[0],
        "best_mean_accuracy": best[1],
        "top_score_tie_count": len(tied),
        "top_score_tie_sequences": [c.get("sequence", []) for c in tied],
        "distinct_sequence_count": len(unique_sequences),
        "top_candidate_complexity": sequence_complexity(ordered[0].get("sequence", [])),
        "complexity_range": [min(sequence_complexity(c.get("sequence", [])) for c in ordered),
                            max(sequence_complexity(c.get("sequence", [])) for c in ordered)],
        "score_gap_to_second": None if len(ordered) < 2 else {
            "exact_demonstrations": best[0] - _score(ordered[1])[0],
            "mean_accuracy": best[1] - _score(ordered[1])[1]},
        "scope": "retained_candidates_only",
        "evidence_status": "candidate_diagnostic",
    }
