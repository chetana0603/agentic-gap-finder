from __future__ import annotations


class RetrievalPlanner:
    """
    Minimal retrieval plan per primary path.
    """

    def plan(self, intent: str) -> dict:
        if intent == "paper_retrieval":
            return {
                "use_claims": True,
                "use_chunks": True,
                "use_graph": False,
                "top_k_claims": 40,
                "top_k_chunks": 20,
            }

        if intent == "paper_understanding":
            return {
                "use_claims": True,
                "use_chunks": True,
                "use_graph": False,
                "top_k_claims": 16,
                "top_k_chunks": 24,
            }

        if intent == "cross_paper_synthesis":
            return {
                "use_claims": True,
                "use_chunks": True,
                "use_graph": False,
                "top_k_claims": 40,
                "top_k_chunks": 24,
            }

        if intent == "gap_discovery":
            return {
                "use_claims": True,
                "use_chunks": True,
                "use_graph": True,
                "top_k_claims": 50,
                "top_k_chunks": 36,
            }

        if intent == "relation_reasoning":
            return {
                "use_claims": True,
                "use_chunks": True,
                "use_graph": True,
                "top_k_claims": 40,
                "top_k_chunks": 16,
            }

        if intent == "concept_explanation":
            return {
                "use_claims": False,
                "use_chunks": True,
                "use_graph": False,
                "top_k_claims": 0,
                "top_k_chunks": 12,
            }

        return {
            "use_claims": True,
            "use_chunks": True,
            "use_graph": False,
            "top_k_claims": 24,
            "top_k_chunks": 16,
        }