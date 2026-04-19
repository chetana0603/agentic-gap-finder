from __future__ import annotations

from typing import Dict, List


class SynthesisAgent:
    """
    Produces cross-paper synthesis only from themes supported by >= 2 papers.
    """

    def synthesize(self, grouped_evidence: List[Dict]) -> List[Dict]:
        outputs: List[Dict] = []

        for group in grouped_evidence or []:
            theme = group.get("theme", "")
            claims = group.get("claims", [])
            paper_count = int(group.get("paper_count", 0))

            if paper_count < 2:
                continue

            summary = self._make_summary(theme, paper_count)
            if not summary:
                continue

            outputs.append({
                "theme": self._pretty_theme(theme),
                "summary": summary,
                "paper_count": paper_count,
            })

        outputs.sort(key=lambda x: x["paper_count"], reverse=True)
        return outputs[:8]

    def _make_summary(self, theme: str, paper_count: int) -> str:
        if theme == "coordination":
            return f"Multiple papers focus on coordination and communication mechanisms, suggesting this is a recurring theme across {paper_count} papers."
        if theme == "scalability":
            return f"Scalability appears repeatedly across {paper_count} papers, especially when methods are extended to larger environments or more agents."
        if theme == "generalization":
            return f"Generalization to unseen tasks, environments, or distributions appears as a recurring concern across {paper_count} papers."
        if theme == "robustness":
            return f"Robustness and stability under changing conditions recur across {paper_count} papers."
        if theme == "sample_efficiency":
            return f"Sample efficiency appears repeatedly across {paper_count} papers, especially around training cost and interaction efficiency."
        if theme == "benchmark_limitations":
            return f"Several papers rely on restricted benchmark settings, making evaluation diversity a recurring cross-paper issue across {paper_count} papers."
        if theme == "interpretability":
            return f"Interpretability is a recurring concern across {paper_count} papers, with limited understanding of why learned behaviors succeed or fail."
        if theme == "real_world_validation":
            return f"Real-world validation and deployment constraints recur across {paper_count} papers, indicating limited validation beyond controlled benchmarks."
        return ""

    def _pretty_theme(self, theme: str) -> str:
        return theme.replace("_", " ").title()