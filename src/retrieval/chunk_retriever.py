class ChunkRetriever:
    def __init__(self, embedder, vector_store, chunk_repo):
        self.embedder = embedder
        self.vector_store = vector_store
        self.chunk_repo = chunk_repo

    def retrieve(self, query: str, top_k: int = 20) -> list[dict]:
        query_embedding = self.embedder.encode_texts([query])[0]
        hits = self.vector_store.search(query_embedding, top_k=top_k)

        results = []
        for hit in hits:
            chunk = self.chunk_repo.get_by_id(hit["id"])
            if chunk:
                chunk["retrieval_score"] = hit["score"]
                results.append(chunk)

        return results