class HypothesisGenerator:
    def generate(self, scored_gaps: list[dict]) -> list[dict]:
        hypotheses = []

        for gap in scored_gaps:
            hypotheses.append({
                "gap_statement": gap["gap_statement"],
                "gap_type": gap["gap_type"],
                "hypothesis": f"A promising research direction is to design methods that directly address: {gap['gap_statement'].lower()}",
                "confidence": gap["confidence"],
            })

        return hypotheses