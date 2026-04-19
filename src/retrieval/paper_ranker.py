from __future__ import annotations

from collections import defaultdict
from typing import Dict, List


class PaperRanker:

    def rank_from_claims(self, claims: List[Dict], top_k: int = 10) -> List[Dict]:
        grouped = defaultdict(list)

        for claim in claims or []:
            pid = claim.get("paper_id")
            if pid:
                grouped[pid].append(claim)

        ranked = []
        for pid, items in grouped.items():
            scores = [float(x.get("retrieval_score", 0.0) or 0.0) for x in items]

            mean_score = sum(scores) / max(len(scores), 1)
            best_score = max(scores) if scores else 0.0
            support_count = len(items)

            final_score = (
                0.55 * mean_score +
                0.25 * best_score +
                0.20 * min(support_count / 5.0, 1.0)
            )

            ranked.append({
                "paper_id": pid,
                "score": final_score,
                "support_count": support_count,
            })

        ranked.sort(key=lambda x: (x["score"], x["support_count"]), reverse=True)
        return ranked[:top_k]

    # -----------------------------
    # 🔥 STRONGER BROAD QUERY FIX
    # -----------------------------
    def broad_query_adjustment(self, query: str, subdomain: str, title: str, abstract: str) -> float:
        q = query.lower()
        text = f"{title} {abstract}".lower()

        if "top papers in reinforcement learning" not in q:
            return 0.0

        score = 0.0

        # ❌ VERY strong penalty for niche domains
        if subdomain in {"computer vision", "finance", "traffic control", "llm-rl"}:
            score -= 0.30

        # ❌ penalize application-heavy words
        if any(k in text for k in [
            "traffic", "routing", "robotics", "quantum", "timeseries",
            "control system", "simulation environment"
        ]):
            score -= 0.25

        # ❌ penalize overly specific settings
        if any(k in text for k in [
            "benchmark", "case study", "real-world dataset",
            "specific task", "deployment"
        ]):
            score -= 0.10

        # ✅ strong boost for core RL theory/methods
        if any(k in text for k in [
            "policy gradient",
            "q-learning",
            "actor-critic",
            "value function",
            "bellman",
            "reinforcement learning algorithm",
            "optimization",
            "learning dynamics",
        ]):
            score += 0.25

        # ✅ boost general RL phrasing
        if any(k in text for k in [
            "reinforcement learning framework",
            "general reinforcement learning",
            "learning algorithm",
            "optimization framework"
        ]):
            score += 0.15

        return score

    # -----------------------------
    # 🔥 STRONGER TITLE FILTER
    # -----------------------------
    def looks_truncated(self, title: str) -> bool:
        if not title:
            return True

        t = title.strip()

        if t.endswith("-"):
            return True

        words = t.lower().split()

        if len(words) < 4:
            return True

        # ❌ stronger bad endings
        bad_endings = {
            "for", "to", "of", "in", "with", "using",
            "guided", "optimization", "model-based",
            "learning", "analysis"
        }

        if words[-1] in bad_endings:
            return True

        # ❌ ALL CAPS incomplete titles
        if t.isupper() and len(words) < 8:
            return True

        return False

    def is_bad_title(self, title: str) -> bool:
        if not title:
            return True

        low = title.lower()

        if any(x in low for x in [
            "introduction",
            "discussion",
            "future work",
            "section",
            "table",
            "figure",
            "published as"
        ]):
            return True

        if self.looks_truncated(title):
            return True

        return False

    # -----------------------------
    # Subdomain inference
    # -----------------------------
    def infer_subdomain(self, title: str, abstract: str) -> str:
        text = f"{title} {abstract}".lower()

        if "multi-agent" in text or "marl" in text:
            return "multi-agent rl"
        if "offline" in text:
            return "offline rl"
        if "vision" in text:
            return "computer vision"
        if "robot" in text:
            return "robotics"
        if "traffic" in text:
            return "traffic control"
        if "language model" in text:
            return "llm-rl"

        return "general"

    # -----------------------------
    # Confidence scoring
    # -----------------------------
    def compute_paper_confidence(
        self,
        score: float,
        support_count: int,
        title: str,
        abstract: str,
        subdomain: str,
        query_subdomain: str,
    ) -> float:

        meta = 0.0
        if title:
            meta += 0.3
        if abstract:
            meta += 0.3
        if subdomain:
            meta += 0.2

        support = min(support_count / 5.0, 1.0)
        base = min(score / 5.0, 1.0)

        sub_match = 1.0 if query_subdomain and subdomain == query_subdomain else 0.0

        confidence = (
            0.4 * base +
            0.25 * support +
            0.2 * meta +
            0.15 * sub_match
        )

        return round(min(confidence, 1.0), 3)