from __future__ import annotations

from pathlib import Path
import json
import networkx as nx


class GraphStore:
    """
    Lightweight graph scaffold for now.
    Block 1 only adds paper and chunk nodes + contains edges.
    Later we will add claim nodes and support/contradict/extend edges.
    """
    def __init__(self) -> None:
        self.graph = nx.DiGraph()

    def add_paper(self, paper: dict) -> None:
        self.graph.add_node(
            paper["paper_id"],
            node_type="paper",
            title=paper.get("title"),
            year=paper.get("year"),
            primary_category=paper.get("primary_category"),
        )

    def add_chunk(self, chunk: dict) -> None:
        self.graph.add_node(
            chunk["chunk_id"],
            node_type="chunk",
            paper_id=chunk["paper_id"],
            chunk_index=chunk["chunk_index"],
        )
        self.graph.add_edge(chunk["paper_id"], chunk["chunk_id"], relation="contains")

    def add_papers_and_chunks(self, papers: list[dict], chunks: list[dict]) -> None:
        for p in papers:
            self.add_paper(p)
        for c in chunks:
            self.add_chunk(c)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = nx.node_link_data(self.graph)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)