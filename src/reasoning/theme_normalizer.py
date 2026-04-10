from __future__ import annotations

from typing import Dict, List


class ThemeNormalizer:
    """
    Maps raw evidence to stable gap themes.
    Generic leftovers become unresolved_generic and should not be shown.
    """

    THEME_KEYWORDS = {
        "generalization": [
            "generalization", "generalize", "transfer", "unseen", "out-of-distribution",
            "distribution shift", "domain shift"
        ],
        "robustness": [
            "robust", "robustness", "non-stationary", "nonstationary",
            "stability", "unstable", "changing conditions"
        ],
        "scalability": [
            "scale", "scalability", "large-scale", "more agents",
            "larger network", "complex environment", "communication overhead"
        ],
        "sample_efficiency": [
            "sample efficiency", "sample-efficient", "data efficiency",
            "expensive training", "training cost", "many interactions"
        ],
        "interpretability": [
            "interpretability", "explainability", "interpretable",
            "black-box", "why it works", "why it fails"
        ],
        "real_world_validation": [
            "real-world", "deployment", "real environment",
            "simulation-only", "sim-to-real", "practical deployment"
        ],
        "coordination": [
            "coordination", "communication", "message passing",
            "cooperation", "credit assignment"
        ],
        "benchmark_limitations": [
            "benchmark", "limited evaluation", "restricted evaluation",
            "few environments", "single benchmark"
        ],
    }

    def normalize(self, evidence_items: List[Dict]) -> List[Dict]:
        normalized = []

        for item in evidence_items or []:
            theme = self._infer_theme(item)
            normalized.append({
                **item,
                "normalized_theme": theme,
            })

        return normalized

    def _infer_theme(self, item: Dict) -> str:
        text = " ".join([
            str(item.get("claim_text", "")),
            str(item.get("text", "")),
            str(item.get("theme_hint", "")),
            str(item.get("claim_type", "")),
        ]).lower()

        for theme, keywords in self.THEME_KEYWORDS.items():
            if any(k in text for k in keywords):
                return theme

        return "unresolved_generic"