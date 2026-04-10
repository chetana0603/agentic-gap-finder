from __future__ import annotations

from typing import Any


class ClaimRepository:
    def __init__(self, conn):
        self.conn = conn

    def insert_many(self, claims: list[dict[str, Any]]) -> None:
        query = """
        INSERT OR REPLACE INTO claims (
            claim_id, paper_id, chunk_id, chunk_index, claim_text,
            normalized_claim, claim_type, confidence, sentence_index,
            evidence_text, extraction_method
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        rows = []
        for c in claims:
            rows.append(
                (
                    c["claim_id"],
                    c["paper_id"],
                    c["chunk_id"],
                    c.get("chunk_index"),
                    c["claim_text"],
                    c.get("normalized_claim"),
                    c.get("claim_type"),
                    c.get("confidence"),
                    c.get("sentence_index"),
                    c.get("evidence_text"),
                    c.get("extraction_method"),
                )
            )

        self.conn.executemany(query, rows)
        self.conn.commit()

    def fetch_all(self) -> list[dict]:
        cursor = self.conn.execute("""
            SELECT * FROM claims
            ORDER BY paper_id, chunk_index, sentence_index
        """)
        return [dict(row) for row in cursor.fetchall()]

    def get_by_id(self, claim_id: str) -> dict | None:
        cursor = self.conn.execute(
            "SELECT * FROM claims WHERE claim_id = ?",
            (claim_id,)
        )
        row = cursor.fetchone()
        return dict(row) if row else None

    def fetch_by_paper_id(self, paper_id: str) -> list[dict]:
        cursor = self.conn.execute("""
            SELECT * FROM claims
            WHERE paper_id = ?
            ORDER BY chunk_index, sentence_index
        """, (paper_id,))
        return [dict(row) for row in cursor.fetchall()]