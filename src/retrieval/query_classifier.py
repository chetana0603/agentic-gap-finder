from __future__ import annotations

import re
from typing import Dict


class QueryClassifier:
    """
    Primary query-to-path router.

    Paths:
    A -> paper_retrieval
    B -> paper_understanding
    C -> cross_paper_synthesis
    D -> gap_discovery
    E -> relation_reasoning
    F -> concept_explanation
    """

    def classify(self, query: str) -> Dict:
        q = (query or "").strip().lower()

        # -----------------------------
        # F. concept explanation
        # -----------------------------
        concept_patterns = [
            r"^\s*what\s+is\s+",
            r"^\s*who\s+is\s+",
            r"^\s*define\s+",
            r"^\s*explain\s+",
            r"^\s*meaning\s+of\s+",
            r"^\s*introduction\s+to\s+",
            r"^\s*overview\s+of\s+",
            r"^\s*how\s+does\s+.*work",
            r"^\s*what\s+does\s+.*mean",
        ]

        # -----------------------------
        # D. gap discovery
        # -----------------------------
        gap_patterns = [
            r"\bresearch gap\b",
            r"\bresearch gaps\b",
            r"\bgap\b",
            r"\bgaps\b",
            r"\bopen challenge\b",
            r"\bopen challenges\b",
            r"\bunderexplored\b",
            r"\bwhat is missing\b",
            r"\bwhat remains unclear\b",
            r"\bfuture work\b",
            r"\bfuture direction\b",
            r"\blimitations?\b",
            r"\bchallenges?\b",
        ]

        # -----------------------------
        # E. relation reasoning
        # -----------------------------
        relation_patterns = [
            r"\bwhich papers support\b",
            r"\bwhich papers contradict\b",
            r"\bwhich papers extend\b",
            r"\bsupport\b",
            r"\bsupports\b",
            r"\bcontradict\b",
            r"\bcontradicts\b",
            r"\bextend\b",
            r"\bextends\b",
            r"\bevidence chain\b",
            r"\bconflicting findings\b",
            r"\bdisagreement\b",
            r"\btradeoff\b",
        ]

        # -----------------------------
        # A. paper retrieval
        # -----------------------------
        paper_retrieval_patterns = [
            r"\btop\s+\d*\s*papers?\b",
            r"\bbest\s+\d*\s*papers?\b",
            r"\brecent\s+papers?\b",
            r"\bresearch\s+papers?\b",
            r"\bfoundational\s+papers?\b",
            r"\bbase\s+papers?\b",
            r"\bkey\s+papers?\b",
            r"\bimportant\s+papers?\b",
            r"\blist\s+papers?\b",
            r"\bshow\s+.*papers?\b",
            r"\bgive\s+.*papers?\b",
            r"\bsurvey papers?\b",
        ]

        # -----------------------------
        # C. cross-paper synthesis
        # -----------------------------
        synthesis_patterns = [
            r"\bcommon\s+methods?\b",
            r"\bcommon\s+limitations?\b",
            r"\bcommon\s+themes?\b",
            r"\bcommon\s+findings?\b",
            r"\btrends?\b",
            r"\bacross\s+papers\b",
            r"\bsynthesis\b",
            r"\bcompare\b",
            r"\bcomparison\b",
            r"\bwhat do papers say\b",
        ]

        # -----------------------------
        # B. paper understanding
        # -----------------------------
        understanding_patterns = [
            r"\bsummarize\b",
            r"\bsummary\b",
            r"\bkey contributions?\b",
            r"\bmethods?\s+used\b",
            r"\bfindings?\b",
            r"\bdataset\b",
            r"\bdatasets\b",
            r"\bfeatures?\b",
            r"\blimitations of .*paper\b",
            r"\bexplain .*paper\b",
            r"\bwhat does .* paper\b",
            r"\bcontributions of\b",
        ]

        # priority order matters
        if any(re.search(p, q) for p in concept_patterns):
            return self._plan(
                intent="concept_explanation",
                target_level="chunk",
                needs_graph_reasoning=False,
                needs_gap_detection=False,
                needs_cross_paper_synthesis=False,
                needs_concept_explanation=True,
                needs_relation_formatting=False,
                show_top_papers=False,
                show_claims=False,
                show_chunks=False,
                show_gaps=False,
                show_synthesis=False,
                show_relation_paths=False,
                show_concept_answer=True,
            )

        if any(re.search(p, q) for p in gap_patterns):
            return self._plan(
                intent="gap_discovery",
                target_level="claim",
                needs_graph_reasoning=True,
                needs_gap_detection=True,
                needs_cross_paper_synthesis=False,
                needs_concept_explanation=False,
                needs_relation_formatting=False,
                show_top_papers=True,
                show_claims=False,
                show_chunks=False,
                show_gaps=True,
                show_synthesis=False,
                show_relation_paths=False,
                show_concept_answer=False,
            )

        if any(re.search(p, q) for p in relation_patterns):
            return self._plan(
                intent="relation_reasoning",
                target_level="claim",
                needs_graph_reasoning=True,
                needs_gap_detection=False,
                needs_cross_paper_synthesis=False,
                needs_concept_explanation=False,
                needs_relation_formatting=True,
                show_top_papers=True,
                show_claims=False,
                show_chunks=False,
                show_gaps=False,
                show_synthesis=False,
                show_relation_paths=True,
                show_concept_answer=False,
            )

        if any(re.search(p, q) for p in paper_retrieval_patterns):
            return self._plan(
                intent="paper_retrieval",
                target_level="paper",
                needs_graph_reasoning=False,
                needs_gap_detection=False,
                needs_cross_paper_synthesis=False,
                needs_concept_explanation=False,
                needs_relation_formatting=False,
                show_top_papers=True,
                show_claims=False,
                show_chunks=False,
                show_gaps=False,
                show_synthesis=False,
                show_relation_paths=False,
                show_concept_answer=False,
            )

        if any(re.search(p, q) for p in synthesis_patterns):
            return self._plan(
                intent="cross_paper_synthesis",
                target_level="claim",
                needs_graph_reasoning=False,
                needs_gap_detection=False,
                needs_cross_paper_synthesis=True,
                needs_concept_explanation=False,
                needs_relation_formatting=False,
                show_top_papers=True,
                show_claims=False,
                show_chunks=False,
                show_gaps=False,
                show_synthesis=True,
                show_relation_paths=False,
                show_concept_answer=False,
            )

        if any(re.search(p, q) for p in understanding_patterns):
            return self._plan(
                intent="paper_understanding",
                target_level="chunk",
                needs_graph_reasoning=False,
                needs_gap_detection=False,
                needs_cross_paper_synthesis=False,
                needs_concept_explanation=False,
                needs_relation_formatting=False,
                show_top_papers=True,
                show_claims=False,
                show_chunks=True,
                show_gaps=False,
                show_synthesis=False,
                show_relation_paths=False,
                show_concept_answer=False,
            )

        # fallback: synthesis for research-like broad queries
        return self._plan(
            intent="cross_paper_synthesis",
            target_level="claim",
            needs_graph_reasoning=False,
            needs_gap_detection=False,
            needs_cross_paper_synthesis=True,
            needs_concept_explanation=False,
            needs_relation_formatting=False,
            show_top_papers=True,
            show_claims=False,
            show_chunks=False,
            show_gaps=False,
            show_synthesis=True,
            show_relation_paths=False,
            show_concept_answer=False,
        )

    def _plan(self, **kwargs) -> Dict:
        return {
            "domain": "reinforcement learning",
            "subdomain": "auto",
            **kwargs,
        }