class SynthesisAgent:
    def synthesize(self, grouped_evidence: list[dict]) -> list[dict]:
        summaries = []

        for group in grouped_evidence[:10]:
            summaries.append({
                "theme": group["theme"],
                "claim_type": group["claim_type"],
                "num_papers": group["num_papers"],
                "num_claims": group["num_claims"],
                "summary": f"Repeated {group['claim_type']} theme across {group['num_papers']} papers: {group['theme']}",
            })

        return summaries