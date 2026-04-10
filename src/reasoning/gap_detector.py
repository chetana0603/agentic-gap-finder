from __future__ import annotations

from collections import defaultdict
from typing import Dict, List


class GapDetector:
    """
    Detects refined research gaps only.
    Generic buckets like open_challenge / unresolved_generic are not surfaced.
    """

    VALID_FINAL_THEMES = {
        "generalization",
        "robustness",
        "scalability",
        "sample_efficiency",
        "interpretability",
        "real_world_validation",
        "coordination",
        "benchmark_limitations",
    }

    BAD_PATTERNS = [
        "open challenge remains under-explored",
        "cross-paper analysis indicates",
        "limitations exist across papers",
        "under-explored across papers",
    ]

    def detect(self, grouped_evidence: List[Dict]) -> List[Dict]:
        theme_buckets = defaultdict(list)

        for group in grouped_evidence or []:
            claims = group.get("claims", [])
            for item in claims:
                theme = item.get("normalized_theme") or item.get("theme_hint") or "unresolved_generic"
                theme_buckets[theme].append(item)

        outputs = []
        for theme, items in theme_buckets.items():
            if theme not in self.VALID_FINAL_THEMES:
                continue

            paper_ids = {x.get("paper_id") for x in items if x.get("paper_id")}
            if len(paper_ids) < 2:
                continue

            evidence = self._select_best_evidence(items, max_items=6)
            statement = self._build_gap_statement(theme)
            explanation = self._build_explanation(theme, len(paper_ids))

            if not self._valid_gap(statement):
                continue

            scores = self._compute_scores(evidence, paper_ids)

            outputs.append({
                "gap_statement": statement,
                "gap_type": theme,
                "explanation": explanation,
                "supporting_paper_count": len(paper_ids),
                "evidence": evidence,
                "confidence": round(scores["confidence_score"], 3),
                "scores": {
                    "query_relevance_score": round(scores["query_relevance_score"], 3),
                    "evidence_strength_score": round(scores["evidence_strength_score"], 3),
                    "cross_paper_consistency_score": round(scores["cross_paper_consistency_score"], 3),
                    "confidence_score": round(scores["confidence_score"], 3),
                },
            })

        outputs.sort(
            key=lambda x: (
                x["scores"]["confidence_score"],
                x["supporting_paper_count"],
            ),
            reverse=True,
        )
        return outputs[:8]

    def _select_best_evidence(self, items: List[Dict], max_items: int = 6) -> List[Dict]:
        ranked = sorted(
            items,
            key=lambda x: (
                float(x.get("retrieval_score", 0.0) or 0.0),
                float(x.get("confidence", 0.0) or 0.0),
            ),
            reverse=True,
        )

        selected = []
        seen = set()
        for item in ranked:
            text = (item.get("claim_text") or item.get("text") or "").strip()
            if not text or text in seen:
                continue
            seen.add(text)
            selected.append(item)
            if len(selected) >= max_items:
                break
        return selected

    def _build_gap_statement(self, theme: str) -> str:
        if theme == "generalization":
            return (
                "Across retrieved papers, generalization to unseen tasks, environments, or distributions "
                "remains under-explored despite strong results on narrower evaluation settings."
            )
        if theme == "robustness":
            return (
                "Cross-paper evidence indicates limited attention to robust performance under non-stationary "
                "or changing conditions, leaving stability beyond controlled settings insufficiently studied."
            )
        if theme == "scalability":
            return (
                "Scalability remains under-addressed across retrieved papers, especially when methods are "
                "extended to larger environments, more agents, or more complex interaction settings."
            )
        if theme == "sample_efficiency":
            return (
                "Sample-efficient learning remains a recurring challenge, with multiple papers showing strong "
                "performance but limited practicality under realistic data and training budgets."
            )
        if theme == "interpretability":
            return (
                "Interpretability remains weak across retrieved papers, with limited work explaining why "
                "learned behaviors succeed, fail, or transfer across settings."
            )
        if theme == "real_world_validation":
            return (
                "Although many papers report strong benchmark performance, real-world validation and "
                "deployment-oriented evaluation remain limited across the retrieved literature."
            )
        if theme == "coordination":
            return (
                "Several papers highlight coordination benefits, but efficient and scalable coordination "
                "mechanisms remain insufficiently studied across more complex multi-agent settings."
            )
        if theme == "benchmark_limitations":
            return (
                "Cross-paper analysis suggests that evaluation remains too benchmark-constrained, with limited "
                "testing across diverse environments, tasks, and failure cases."
            )
        return ""

    def _build_explanation(self, theme: str, paper_count: int) -> str:
        return (
            f"This gap is supported by recurring limitation or future-work evidence across {paper_count} papers. "
            f"The issue appears repeatedly around {theme.replace('_', ' ')} rather than being confined to a single paper."
        )

    def _compute_scores(self, evidence: List[Dict], paper_ids: set) -> Dict[str, float]:
        if not evidence:
            return {
                "query_relevance_score": 0.0,
                "evidence_strength_score": 0.0,
                "cross_paper_consistency_score": 0.0,
                "confidence_score": 0.0,
            }

        evidence_strength = sum(
            (
                float(e.get("retrieval_score", 0.0) or 0.0)
                + float(e.get("confidence", 0.0) or 0.0)
            ) / 2.0
            for e in evidence
        ) / len(evidence)

        cross_paper_consistency = min(len(paper_ids) / 4.0, 1.0)
        query_relevance = min(len(evidence) / 5.0, 1.0)

        confidence = (
            0.35 * evidence_strength
            + 0.35 * cross_paper_consistency
            + 0.30 * query_relevance
        )

        return {
            "query_relevance_score": query_relevance,
            "evidence_strength_score": evidence_strength,
            "cross_paper_consistency_score": cross_paper_consistency,
            "confidence_score": confidence,
        }

    def _valid_gap(self, statement: str) -> bool:
        lower = (statement or "").lower().strip()
        if len(lower.split()) < 10:
            return False
        if any(bad in lower for bad in self.BAD_PATTERNS):
            return False
        return True