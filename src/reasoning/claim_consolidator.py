class ClaimConsolidator:
    def consolidate(self, claims: list[dict]) -> list[dict]:
        seen = set()
        unique = []

        for claim in claims:
            key = claim.get("normalized_claim") or claim["claim_text"].strip().lower()
            if key not in seen:
                seen.add(key)
                unique.append(claim)

        return unique