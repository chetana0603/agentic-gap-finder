from __future__ import annotations

from typing import Dict, List, Tuple


class ContradictionFilter:
    """
    Separates likely contradiction/tradeoff evidence from limitation/future-work evidence
    before final gap generation.
    """

    CONTRADICTION_TRIGGERS = [
        "contradict",
        "conflict",
        "in contrast",
        "however",
        "tradeoff",
        "trade-off",
        "while improving",
        "at the cost of",
        "but reduces",
        "but hurts",
        "mixed results",
    ]

    def split(self, evidence_items: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        contradiction_items: List[Dict] = []
        non_contradiction_items: List[Dict] = []

        for item in evidence_items or []:
            text = " ".join([
                str(item.get("claim_text", "")),
                str(item.get("text", "")),
                str(item.get("claim_type", "")),
            ]).lower()

            if any(trigger in text for trigger in self.CONTRADICTION_TRIGGERS):
                contradiction_items.append(item)
            else:
                non_contradiction_items.append(item)

        return non_contradiction_items, contradiction_items