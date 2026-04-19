from __future__ import annotations

from collections import defaultdict
from typing import Dict, List


class EvidenceAggregator:
    """
    Aggregates evidence into stable themes.
    Never uses raw text fragments as final themes.
    """

    def aggregate(self, evidence_items: List[Dict]) -> List[Dict]:
        theme_buckets = defaultdict(list)

        for item in evidence_items or []:
            theme = (
                item.get("normalized_theme")
                or item.get("theme_hint")
                or self._infer_theme_from_item(item)
            )

            if not theme or theme == "unresolved_generic":
                continue

            theme_buckets[theme].append(item)

        groups = []
        for theme, items in theme_buckets.items():
            paper_ids = {x.get("paper_id") for x in items if x.get("paper_id")}
            groups.append({
                "theme": theme,
                "claims": items,
                "paper_count": len(paper_ids),
            })

        groups.sort(key=lambda x: (x["paper_count"], len(x["claims"])), reverse=True)
        return groups

    def _infer_theme_from_item(self, item: Dict) -> str:
        text = " ".join([
            str(item.get("claim_text", "")),
            str(item.get("text", "")),
            str(item.get("claim_type", "")),
        ]).lower()

        mapping = {
            "coordination": ["coordination", "communication", "credit assignment", "cooperation"],
            "scalability": ["scale", "scalability", "large-scale", "more agents", "overhead"],
            "generalization": ["generalization", "transfer", "unseen", "domain shift"],
            "robustness": ["robust", "non-stationary", "stability", "unstable"],
            "sample_efficiency": ["sample efficiency", "training cost", "many interactions"],
            "benchmark_limitations": ["benchmark", "restricted evaluation", "few environments"],
            "interpretability": ["interpretability", "explainability", "black-box"],
            "real_world_validation": ["real-world", "deployment", "sim-to-real"],
        }

        for theme, keywords in mapping.items():
            if any(k in text for k in keywords):
                return theme

        return "unresolved_generic"