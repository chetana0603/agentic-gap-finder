class RelationExtractor:
    """
    Simple placeholder relation extractor.
    Later replace with semantic / LLM relation classification.
    """

    def classify_relation(self, claim_a: str, claim_b: str) -> str:
        a = claim_a.lower()
        b = claim_b.lower()

        if a == b:
            return "supports"

        if any(word in a for word in ["not", "however", "fails"]) and \
           any(word in b for word in ["improves", "effective", "outperforms"]):
            return "contradicts"

        return "extends"

    def build_relations(self, claims: list[dict]) -> list[dict]:
        relations = []
        for i in range(len(claims)):
            for j in range(i + 1, len(claims)):
                rel = self.classify_relation(claims[i]["text"], claims[j]["text"])
                relations.append({
                    "source_claim_id": claims[i]["claim_id"],
                    "target_claim_id": claims[j]["claim_id"],
                    "relation": rel
                })
        return relations