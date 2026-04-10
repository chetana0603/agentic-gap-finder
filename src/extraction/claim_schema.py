from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Claim:
    claim_id: str
    paper_id: str
    chunk_id: str
    chunk_index: int
    claim_text: str
    normalized_claim: str
    claim_type: str
    confidence: float
    sentence_index: int
    evidence_text: str
    extraction_method: str = "heuristic"

    def to_dict(self) -> dict:
        return asdict(self)