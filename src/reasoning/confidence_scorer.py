class ConfidenceScorer:
    def score(self, gaps: list[dict], query: str) -> list[dict]:
        scored = []

        q_words = set(query.lower().split())

        for gap in gaps:
            evidence = gap.get("evidence", [])
            num_papers = gap.get("num_papers", 0)
            num_claims = len(evidence)

            evidence_strength = min(1.0, num_claims / 6.0)
            diversity_score = min(1.0, num_papers / 4.0)

            gap_words = set(gap["gap_statement"].lower().split())
            overlap = len(q_words.intersection(gap_words))
            query_relevance = min(1.0, overlap / 4.0) if overlap else 0.3

            confidence = round((0.4 * evidence_strength) + (0.3 * diversity_score) + (0.3 * query_relevance), 3)

            gap["scores"] = {
                "query_relevance_score": round(query_relevance, 3),
                "evidence_strength_score": round(evidence_strength, 3),
                "cross_paper_consistency_score": round(diversity_score, 3),
                "confidence_score": confidence,
            }
            gap["confidence"] = confidence
            scored.append(gap)

        scored.sort(key=lambda x: x["confidence"], reverse=True)
        return scored