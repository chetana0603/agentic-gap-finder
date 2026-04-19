from __future__ import annotations

from collections import defaultdict
from typing import Dict, List


class RelationFormatter:
    """
    Structured relation formatter for:
    - support
    - contradiction
    - extension
    - limitation
    - method
    - challenge_vs_solution

    Priority rule:
    If a theme has both limitation and method evidence, show only
    challenge_vs_solution for that theme and suppress other duplicate
    theme-level outputs.
    """

    def build_paths(self, claims: List[Dict], query: str = "") -> List[Dict]:
        if not claims:
            return []

        grouped = defaultdict(list)

        for c in claims:
            theme = self._infer_theme(c)
            rel = self._infer_relation(c)
            grouped[(theme, rel)].append(c)

        outputs: List[Dict] = []
        used_themes = set()

        wants_contradiction = any(
            k in query.lower()
            for k in ["contradiction", "conflict", "disagree", "tradeoff", "trade-off"]
        )

        # -----------------------------
        # NEW: challenge vs solution grouping
        # -----------------------------
        challenge_solution_groups = defaultdict(lambda: {"limitation": [], "method": []})

        for c in claims:
            theme = self._infer_theme(c)
            rel = self._infer_relation(c)

            if rel in {"limitation", "method"}:
                challenge_solution_groups[theme][rel].append(c)

        # -----------------------------
        # Priority outputs: challenge_vs_solution
        # -----------------------------
        for theme, buckets in challenge_solution_groups.items():
            if buckets["limitation"] and buckets["method"]:
                merged = self._dedupe_evidence(buckets["limitation"] + buckets["method"])
                papers = list({
                    x.get("paper_id")
                    for x in merged
                    if x.get("paper_id")
                })

                outputs.append({
                    "relation_type": "challenge_vs_solution",
                    "theme": theme,
                    "paper_count": len(papers),
                    "papers": papers[:8],
                    "evidence": merged[:6],
                    "summary": self._make_summary("challenge_vs_solution", theme, len(papers)),
                })

                used_themes.add(theme)

        # -----------------------------
        # Remaining grouped outputs
        # -----------------------------
        for (theme, rel), items in grouped.items():
            # Skip duplicate theme outputs if already represented by challenge_vs_solution
            if theme in used_themes:
                continue

            papers = list({x.get("paper_id") for x in items if x.get("paper_id")})
            deduped_items = self._dedupe_evidence(items)

            # contradiction requires >= 2 papers
            if rel == "contradiction" and len(papers) < 2:
                continue

            # suppress support if user explicitly asked for contradictions
            if wants_contradiction and rel == "support":
                continue

            # avoid weak 1-paper support buckets
            if rel == "support" and len(papers) < 2:
                continue

            # avoid weak 1-paper extension buckets unless explicitly useful
            if rel == "extension" and len(papers) < 1:
                continue

            outputs.append({
                "relation_type": rel,
                "theme": theme,
                "paper_count": len(papers),
                "papers": papers[:8],
                "evidence": deduped_items[:5],
                "summary": self._make_summary(rel, theme, len(papers)),
            })

        outputs.sort(
            key=lambda x: (
                self._relation_priority(x["relation_type"]),
                x["paper_count"],
                len(x["evidence"]),
            ),
            reverse=True,
        )
        return outputs

    def _infer_relation(self, claim: Dict) -> str:
        text = (claim.get("claim_text") or "").lower()
        claim_type = (claim.get("claim_type") or "").lower()

        limitation_markers = [
            "limitation",
            "challenge",
            "difficult",
            "fails to",
            "does not scale",
            "problem",
            "data scarcity",
            "distribution shift",
            "unstable",
            "sub-optimal",
            "partial observability",
            "out-of-distribution",
            "ood",
            "however",
            "but",
        ]

        method_markers = [
            "we propose",
            "we introduce",
            "we present",
            "our method",
            "we develop",
            "framework",
            "we formulate",
            "we address",
            "we derive",
        ]

        contradiction_markers = [
            "contradict",
            "conflict",
            "in contrast",
            "tradeoff",
            "trade-off",
            "at the cost of",
            "but reduces",
            "but hurts",
            "mixed results",
        ]

        extension_markers = [
            "extend",
            "build on",
            "follow-up",
            "follow up",
            "improves on",
            "generalizes",
        ]

        if any(k in text for k in contradiction_markers) or "contradict" in claim_type:
            return "contradiction"

        if any(k in text for k in extension_markers) or "extend" in claim_type:
            return "extension"

        if any(k in text for k in method_markers) or claim_type == "method":
            return "method"

        if any(k in text for k in limitation_markers) or claim_type == "limitation":
            return "limitation"

        return "support"

    def _infer_theme(self, claim: Dict) -> str:
        text = " ".join([
            str(claim.get("claim_text", "")),
            str(claim.get("theme_hint", "")),
            str(claim.get("normalized_theme", "")),
        ]).lower()

        if any(k in text for k in ["coordination", "communication", "credit assignment", "neighbor-aware"]):
            return "coordination"

        if any(k in text for k in ["scale", "scalability", "many agents", "large-scale", "overhead"]):
            return "scalability"

        if any(k in text for k in ["robust", "unstable", "non-stationary", "stability"]):
            return "robustness"

        if any(k in text for k in ["partial observability", "incomplete information"]):
            return "partial observability"

        if any(k in text for k in ["out-of-distribution", "ood", "distribution shift", "unseen"]):
            return "ood generalization"

        if any(k in text for k in ["offline", "dataset coverage", "data scarcity", "limited data"]):
            return "offline data limitations"

        if any(k in text for k in ["exploration", "sample efficiency", "intrinsic motivation"]):
            return "exploration"

        if any(k in text for k in [
            "optimization dynamics",
            "learning dynamics",
            "convergence",
            "policy instability",
            "critic learning",
            "bootstrapped updates",
            "q-value iteration",
        ]):
            return "learning dynamics"

        return "general"

    def _dedupe_evidence(self, items: List[Dict]) -> List[Dict]:
        out: List[Dict] = []
        seen = set()

        for item in items:
            text = (item.get("claim_text") or "").strip()
            if not text:
                continue
            if text in seen:
                continue
            seen.add(text)
            out.append(item)

        return out

    def _make_summary(self, rel: str, theme: str, n: int) -> str:
        if rel == "challenge_vs_solution":
            return f"Papers identify challenges and competing solutions around {theme} across {n} papers."
        if rel == "contradiction":
            return f"Trade-offs and conflicting evidence around {theme} across {n} papers."
        if rel == "extension":
            return f"Follow-up and extension work around {theme} across {n} papers."
        if rel == "limitation":
            return f"Recurring limitations around {theme} appear across {n} papers."
        if rel == "method":
            return f"Method-focused evidence around {theme} appears across {n} papers."
        return f"Consistent evidence supporting {theme} across {n} papers."

    def _relation_priority(self, relation_type: str) -> int:
        priority = {
            "challenge_vs_solution": 6,
            "contradiction": 5,
            "extension": 4,
            "limitation": 3,
            "method": 2,
            "support": 1,
        }
        return priority.get(relation_type, 0)