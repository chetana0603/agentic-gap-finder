class ClaimRetriever:
    def __init__(self, embedder, vector_store, claim_repo):
        self.embedder = embedder
        self.vector_store = vector_store
        self.claim_repo = claim_repo

    def retrieve(self, query: str, top_k: int = 20) -> list[dict]:
        query_embedding = self.embedder.encode_texts([query])[0]
        hits = self.vector_store.search(query_embedding, top_k=top_k)

        results = []
        for hit in hits:
            claim = self.claim_repo.get_by_id(hit["id"])
            if claim:
                claim["retrieval_score"] = hit["score"]
                results.append(claim)

        return results