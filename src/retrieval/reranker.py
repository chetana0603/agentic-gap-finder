class Reranker:
    def rerank_claims(self, query: str, claims: list[dict]) -> list[dict]:
        return sorted(
            claims,
            key=lambda x: (x.get("retrieval_score", 0.0), x.get("confidence", 0.0)),
            reverse=True,
        )

    def rerank_chunks(self, query: str, chunks: list[dict]) -> list[dict]:
        return sorted(
            chunks,
            key=lambda x: x.get("retrieval_score", 0.0),
            reverse=True,
        )