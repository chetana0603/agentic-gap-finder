from __future__ import annotations

from collections import defaultdict
from typing import Dict, List


class RelationFormatter:
    """
    Builds support / contradiction / extension buckets.
    """

    def build_paths(self, claims: List[Dict]) -> List[Dict]:
        if not claims:
            return []

        buckets = defaultdict(list)

        for claim in claims:
            relation_type = self._infer_relation(
                claim_type=(claim.get("claim_type") or "").lower(),
                text=(claim.get("claim_text") or "").lower(),
            )
            buckets[relation_type].append(claim)

        outputs = []
        for relation_type, items in buckets.items():
            paper_ids = sorted({x.get("paper_id") for x in items if x.get("paper_id")})
            outputs.append({
                "relation_type": relation_type,
                "paper_count": len(paper_ids),
                "papers": paper_ids[:8],
                "evidence": items[:6],
                "summary": self._make_summary(relation_type, len(paper_ids)),
            })

        outputs.sort(key=lambda x: x["paper_count"], reverse=True)
        return outputs

    def _infer_relation(self, claim_type: str, text: str) -> str:
        if "contradict" in claim_type or "contradict" in text or "conflict" in text:
            return "contradiction"
        if "extend" in claim_type or "extend" in text or "build on" in text:
            return "extension"
        return "support"

    def _make_summary(self, relation_type: str, paper_count: int) -> str:
        if relation_type == "support":
            return f"Retrieved evidence mainly supports a recurring direction across {paper_count} papers."
        if relation_type == "contradiction":
            return f"Retrieved evidence shows disagreement or conflicting findings across {paper_count} papers."
        if relation_type == "extension":
            return f"Retrieved evidence suggests follow-on extensions across {paper_count} papers."
        return f"Retrieved evidence forms a relation path across {paper_count} papers."