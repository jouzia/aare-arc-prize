"""Reproducible experiment record utilities (JSON serializable)."""
from dataclasses import dataclass, asdict
from typing import Any

@dataclass
class ExperimentRecord:
    experiment_id: str
    task_ids: list[str]
    strategy_name: str
    hypothesis: str
    evidence_status: str = "hypothesis"
    split: str = "training_demonstrations"
    seed: int | None = None
    notes: str = ""
    results: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.evidence_status not in {
            "hypothesis", "demonstration_audited", "robustness_audited",
            "validation_evaluated", "held_out_evaluated"
        }:
            raise ValueError("Unknown evidence status.")
        if self.split not in {"training_demonstrations", "validation", "held_out"}:
            raise ValueError("Unknown data split.")
        return asdict(self)
