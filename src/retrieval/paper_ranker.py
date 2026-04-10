from collections import defaultdict


class PaperRanker:
    def rank_from_claims(self, claims: list[dict], top_k: int = 10) -> list[dict]:
        paper_scores = defaultdict(float)
        paper_counts = defaultdict(int)

        for claim in claims:
            pid = claim["paper_id"]
            paper_scores[pid] += float(claim.get("retrieval_score", 0.0)) + float(claim.get("confidence", 0.0))
            paper_counts[pid] += 1

        ranked = []
        for pid, score in paper_scores.items():
            ranked.append({
                "paper_id": pid,
                "score": score,
                "supporting_claim_count": paper_counts[pid],
            })

        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked[:top_k]

    def rank_from_chunks(self, chunks: list[dict], top_k: int = 10) -> list[dict]:
        paper_scores = defaultdict(float)
        chunk_counts = defaultdict(int)

        for chunk in chunks:
            pid = chunk["paper_id"]
            paper_scores[pid] += float(chunk.get("retrieval_score", 0.0))
            chunk_counts[pid] += 1

        ranked = []
        for pid, score in paper_scores.items():
            ranked.append({
                "paper_id": pid,
                "score": score,
                "supporting_chunk_count": chunk_counts[pid],
            })

        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked[:top_k]