from __future__ import annotations

from typing import Any


class TextChunker:
    def __init__(
        self,
        chunk_size_words: int = 350,
        overlap_words: int = 70,
        min_chunk_words: int = 80,
    ) -> None:
        self.chunk_size_words = chunk_size_words
        self.overlap_words = overlap_words
        self.min_chunk_words = min_chunk_words

    def chunk_text(self, text: str) -> list[str]:
        words = text.split()
        if not words:
            return []

        chunks = []
        step = max(1, self.chunk_size_words - self.overlap_words)

        for start in range(0, len(words), step):
            end = start + self.chunk_size_words
            chunk_words = words[start:end]

            if len(chunk_words) < self.min_chunk_words and start != 0:
                continue

            chunks.append(" ".join(chunk_words))

            if end >= len(words):
                break

        return chunks

    def build_chunks_for_paper(self, paper: dict[str, Any]) -> list[dict[str, Any]]:
        text = paper["cleaned_text"]
        chunks = self.chunk_text(text)

        max_chunks = paper.get("max_chunks", 150)
        chunks = chunks[:max_chunks]

        chunk_records = []
        for idx, chunk_text in enumerate(chunks):
            chunk_records.append(
                {
                    "chunk_id": f'{paper["paper_id"]}_chunk_{idx}',
                    "paper_id": paper["paper_id"],
                    "chunk_index": idx,
                    "section_name": None,
                    "text": chunk_text,
                    "word_count": len(chunk_text.split()),
                }
            )

        return chunk_records