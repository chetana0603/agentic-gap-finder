from __future__ import annotations

import json
from typing import Any


class PaperRepository:
    def __init__(self, conn):
        self.conn = conn

    def insert_many(self, papers: list[dict[str, Any]]) -> None:
        query = """
        INSERT OR REPLACE INTO papers (
            paper_id, title, authors, year, abstract, source_file, source_path,
            domain, subdomain, published, updated, primary_category, categories, num_pages
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        rows = []
        for p in papers:
            rows.append(
                (
                    p["paper_id"],
                    p.get("title"),
                    json.dumps(p.get("authors", []), ensure_ascii=False),
                    p.get("year"),
                    p.get("abstract"),
                    p.get("source_file"),
                    p.get("source_path"),
                    p.get("domain"),
                    p.get("subdomain"),
                    p.get("published"),
                    p.get("updated"),
                    p.get("primary_category"),
                    json.dumps(p.get("categories", []), ensure_ascii=False),
                    p.get("num_pages"),
                )
            )

        self.conn.executemany(query, rows)
        self.conn.commit()

    def fetch_all(self) -> list[dict]:
        cursor = self.conn.execute("SELECT * FROM papers")
        return [dict(row) for row in cursor.fetchall()]

    def get_by_id(self, paper_id: str) -> dict | None:
        cursor = self.conn.execute(
            "SELECT * FROM papers WHERE paper_id = ?",
            (paper_id,)
        )
        row = cursor.fetchone()
        return dict(row) if row else None


class ChunkRepository:
    def __init__(self, conn):
        self.conn = conn

    def insert_many(self, chunks: list[dict[str, Any]]) -> None:
        query = """
        INSERT OR REPLACE INTO chunks (
            chunk_id, paper_id, chunk_index, section_name, text, word_count
        ) VALUES (?, ?, ?, ?, ?, ?)
        """

        rows = []
        for c in chunks:
            rows.append(
                (
                    c["chunk_id"],
                    c["paper_id"],
                    c["chunk_index"],
                    c.get("section_name"),
                    c["text"],
                    c.get("word_count"),
                )
            )

        self.conn.executemany(query, rows)
        self.conn.commit()

    def fetch_all(self) -> list[dict]:
        cursor = self.conn.execute("SELECT * FROM chunks ORDER BY paper_id, chunk_index")
        return [dict(row) for row in cursor.fetchall()]

    def get_by_id(self, chunk_id: str) -> dict | None:
        cursor = self.conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = ?",
            (chunk_id,)
        )
        row = cursor.fetchone()
        return dict(row) if row else None

    def fetch_by_paper_id(self, paper_id: str) -> list[dict]:
        cursor = self.conn.execute("""
            SELECT * FROM chunks
            WHERE paper_id = ?
            ORDER BY chunk_index
        """, (paper_id,))
        return [dict(row) for row in cursor.fetchall()]