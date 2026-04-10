from collections import defaultdict


class EvidenceAggregator:
    def aggregate(self, claims: list[dict]) -> list[dict]:
        grouped = defaultdict(list)

        for claim in claims:
            claim_type = claim.get("claim_type", "unknown")
            key = f"{claim_type}::{self._theme_key(claim['claim_text'])}"
            grouped[key].append(claim)

        evidence_groups = []
        for key, items in grouped.items():
            claim_type, theme = key.split("::", 1)
            evidence_groups.append({
                "theme": theme,
                "claim_type": claim_type,
                "claims": items,
                "num_claims": len(items),
                "num_papers": len(set(c["paper_id"] for c in items)),
            })

        evidence_groups.sort(key=lambda x: (x["num_papers"], x["num_claims"]), reverse=True)
        return evidence_groups

    def _theme_key(self, text: str) -> str:
        words = text.lower().split()
        return " ".join(words[:6])