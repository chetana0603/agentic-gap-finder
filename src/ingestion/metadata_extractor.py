from __future__ import annotations

import re
from typing import Any


class MetadataExtractor:
    def extract_from_parsed_paper(self, parsed_paper: dict[str, Any], arxiv_meta: dict | None = None) -> dict:
        full_text = parsed_paper.get("full_text", "")
        first_page_text = ""
        if parsed_paper.get("pages"):
            first_page_text = parsed_paper["pages"][0].get("text", "")

        title = None
        authors = []
        abstract = None
        year = None

        # Prefer arXiv metadata if available
        if arxiv_meta:
            title = arxiv_meta.get("title")
            authors = arxiv_meta.get("authors", [])
            abstract = arxiv_meta.get("summary")
            year = self._extract_year(arxiv_meta.get("published", ""))

        if not title:
            title = self._extract_title_from_text(first_page_text) or parsed_paper["file_name"].replace(".pdf", "")

        if not abstract:
            abstract = self._extract_abstract(full_text)

        if year is None:
            year = self._extract_year(full_text)

        return {
            "title": title,
            "authors": authors,
            "abstract": abstract,
            "year": year,
        }

    def _extract_title_from_text(self, text: str) -> str | None:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return None

        # naive heuristic: first substantial line
        for line in lines[:12]:
            if len(line.split()) >= 4 and len(line) < 250:
                return line
        return None

    def _extract_abstract(self, text: str) -> str | None:
        match = re.search(
            r"(?is)\babstract\b[:\s]*?(.*?)(?:\n\s*\n|\bintroduction\b)",
            text
        )
        if match:
            return re.sub(r"\s+", " ", match.group(1)).strip()
        return None

    def _extract_year(self, text: str) -> int | None:
        if not text:
            return None
        match = re.search(r"\b(19\d{2}|20\d{2})\b", text)
        return int(match.group(1)) if match else None