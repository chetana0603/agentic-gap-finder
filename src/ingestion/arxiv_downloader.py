from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List
from urllib.parse import urlencode

import feedparser
import requests


@dataclass
class ArxivPaper:
    paper_id: str
    title: str
    authors: list[str]
    summary: str
    published: str
    updated: str
    primary_category: str
    categories: list[str]
    pdf_url: str
    abs_url: str


class ArxivDownloader:
    def __init__(
        self,
        base_url: str,
        request_delay_seconds: int = 3,
        timeout: int = 60,
    ) -> None:
        self.base_url = base_url
        self.request_delay_seconds = request_delay_seconds
        self.timeout = timeout

    def build_search_query(self, category: str, query_terms: list[str]) -> str:
        quoted_terms = [f'all:"{term}"' for term in query_terms]
        term_block = " OR ".join(quoted_terms)
        return f"cat:{category} AND ({term_block})"

    def fetch_metadata(
        self,
        category: str,
        query_terms: list[str],
        max_results: int = 50,
        sort_by: str = "submittedDate",
        sort_order: str = "descending",
        start: int = 0,
    ) -> list[ArxivPaper]:
        search_query = self.build_search_query(category, query_terms)

        params = {
            "search_query": search_query,
            "start": start,
            "max_results": max_results,
            "sortBy": sort_by,
            "sortOrder": sort_order,
        }

        url = f"{self.base_url}?{urlencode(params)}"
        response = requests.get(url, timeout=self.timeout)
        response.raise_for_status()

        feed = feedparser.parse(response.text)
        papers: list[ArxivPaper] = []

        for entry in feed.entries:
            pdf_url = ""
            abs_url = getattr(entry, "id", "")

            for link in entry.get("links", []):
                href = link.get("href", "")
                title = link.get("title", "")
                link_type = link.get("type", "")

                if title == "pdf" or link_type == "application/pdf" or "/pdf/" in href:
                    pdf_url = href
                elif link.get("rel") == "alternate":
                    abs_url = href or abs_url

            authors = [a.get("name", "") for a in entry.get("authors", [])]

            primary_category = ""
            if "arxiv_primary_category" in entry:
                primary_category = entry["arxiv_primary_category"].get("term", "")

            categories = [tag.get("term", "") for tag in entry.get("tags", [])]

            raw_id = entry.get("id", "")
            paper_id = raw_id.split("/abs/")[-1].replace("/", "_")

            papers.append(
                ArxivPaper(
                    paper_id=paper_id,
                    title=entry.get("title", "").strip().replace("\n", " "),
                    authors=authors,
                    summary=entry.get("summary", "").strip().replace("\n", " "),
                    published=entry.get("published", ""),
                    updated=entry.get("updated", ""),
                    primary_category=primary_category,
                    categories=categories,
                    pdf_url=pdf_url,
                    abs_url=abs_url,
                )
            )

        return papers

    def fetch_all_papers(
        self,
        category: str,
        query_terms: list[str],
        total_results: int,
        sort_by: str,
        sort_order: str,
        batch_size: int = 50,
    ) -> list[ArxivPaper]:
        all_papers: list[ArxivPaper] = []
        seen_ids: set[str] = set()
        start = 0

        while len(all_papers) < total_results:
            remaining = total_results - len(all_papers)
            current_batch = min(batch_size, remaining)

            papers = self.fetch_metadata(
                category=category,
                query_terms=query_terms,
                max_results=current_batch,
                sort_by=sort_by,
                sort_order=sort_order,
                start=start,
            )

            if not papers:
                print("No more papers returned by arXiv.")
                break

            new_count = 0
            for paper in papers:
                if paper.paper_id not in seen_ids:
                    seen_ids.add(paper.paper_id)
                    all_papers.append(paper)
                    new_count += 1

            print(f"Fetched {len(all_papers)} unique papers so far...")

            if new_count == 0:
                print("No new unique papers found in this batch. Stopping.")
                break

            start += current_batch

            if len(all_papers) < total_results:
                time.sleep(self.request_delay_seconds)

        return all_papers[:total_results]

    def download_pdf(self, pdf_url: str, save_path: str) -> bool:
        if not pdf_url:
            return False

        response = requests.get(pdf_url, timeout=self.timeout, stream=True)
        response.raise_for_status()

        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

        return True

    def download_latest_rl_papers(
        self,
        raw_papers_dir: str,
        category: str,
        query_terms: list[str],
        max_results: int,
        sort_by: str,
        sort_order: str,
        batch_size: int = 50,
    ) -> list[dict]:
        papers = self.fetch_all_papers(
            category=category,
            query_terms=query_terms,
            total_results=max_results,
            sort_by=sort_by,
            sort_order=sort_order,
            batch_size=batch_size,
        )

        downloaded: list[dict] = []
        raw_dir = Path(raw_papers_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)

        for i, paper in enumerate(papers, start=1):
            pdf_filename = f"{paper.paper_id}.pdf"
            pdf_path = str(raw_dir / pdf_filename)

            already_exists = Path(pdf_path).exists()
            downloaded_ok = already_exists

            try:
                if not already_exists:
                    downloaded_ok = self.download_pdf(paper.pdf_url, pdf_path)

                record = {
                    **asdict(paper),
                    "source_file": pdf_filename,
                    "source_path": pdf_path,
                    "downloaded": downloaded_ok,
                }
                downloaded.append(record)

                status = "exists" if already_exists else ("downloaded" if downloaded_ok else "skipped")
                print(f"[{i}/{len(papers)}] {status}: {paper.paper_id}")

            except Exception as e:
                print(f"[{i}/{len(papers)}] failed: {paper.paper_id} | {e}")
                downloaded.append(
                    {
                        **asdict(paper),
                        "source_file": pdf_filename,
                        "source_path": pdf_path,
                        "downloaded": False,
                        "download_error": str(e),
                    }
                )

            if i < len(papers):
                time.sleep(self.request_delay_seconds)

        return downloaded