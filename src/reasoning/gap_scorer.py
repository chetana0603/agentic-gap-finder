class GapScorer:
    def score(self, gaps):
        for g in gaps:
            evidence_score = min(1.0, g["num_papers"] / 5)
            novelty_score = 1.0 - evidence_score

            g["confidence"] = (evidence_score + novelty_score) / 2

        return gaps