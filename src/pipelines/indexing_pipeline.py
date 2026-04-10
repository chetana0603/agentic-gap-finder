from __future__ import annotations

from datetime import datetime
from pathlib import Path

from src.ingestion.arxiv_downloader import ArxivDownloader
from src.ingestion.pdf_parser import PDFParser
from src.ingestion.text_cleaner import TextCleaner
from src.ingestion.chunker import TextChunker
from src.ingestion.metadata_extractor import MetadataExtractor

from src.extraction.claim_extractor import ClaimExtractor

from src.embeddings.embedder import Embedder

from src.storage.db import Database
from src.storage.repositories import PaperRepository, ChunkRepository
from src.storage.claim_repository import ClaimRepository
from src.storage.vector_store import FaissVectorStore
from src.storage.graph_store import GraphStore

from src.utils.io import save_json
from src.utils.ids import stable_id


class IndexingPipeline:
    def __init__(self, config: dict, logger) -> None:
        self.config = config
        self.logger = logger

    def run(self) -> dict:
        self.logger.info("Starting indexing pipeline...")

        # 1. Use existing PDFs if enough are already present
        raw_dir = Path(self.config["paths"]["raw_papers"])
        raw_dir.mkdir(parents=True, exist_ok=True)

        arxiv_conf = self.config["arxiv"]

        existing_pdfs = list(raw_dir.glob("*.pdf"))
        existing_pdfs = existing_pdfs[: arxiv_conf["max_results"]]

        self.logger.info("Found %d existing PDFs.", len(existing_pdfs))

        if arxiv_conf.get("skip_if_exists", True) and len(existing_pdfs) >= arxiv_conf["max_results"]:
            self.logger.info("Skipping download — using existing papers.")

            arxiv_papers = []
            for pdf in existing_pdfs:
                paper_id = pdf.stem
                arxiv_papers.append(
                    {
                        "paper_id": paper_id,
                        "title": "",
                        "authors": [],
                        "summary": "",
                        "abstract": "",
                        "source_file": pdf.name,
                        "source_path": str(pdf),
                        "downloaded": True,
                        "published": None,
                        "updated": None,
                        "primary_category": arxiv_conf["category"],
                        "categories": [arxiv_conf["category"]],
                    }
                )
        else:
            self.logger.info("Downloading latest RL papers from arXiv...")

            downloader = ArxivDownloader(
                base_url=arxiv_conf["base_url"],
                request_delay_seconds=arxiv_conf["request_delay_seconds"],
            )

            arxiv_papers = downloader.download_latest_rl_papers(
                raw_papers_dir=self.config["paths"]["raw_papers"],
                category=arxiv_conf["category"],
                query_terms=arxiv_conf["query_terms"],
                max_results=arxiv_conf["max_results"],
                sort_by=arxiv_conf["sort_by"],
                sort_order=arxiv_conf["sort_order"],
                batch_size=50,
            )

            arxiv_papers = [p for p in arxiv_papers if p.get("downloaded", True)]

        self.logger.info("Using %d papers.", len(arxiv_papers))

        # 2. Parse PDFs + chunk
        parser = PDFParser()
        cleaner = TextCleaner()
        metadata_extractor = MetadataExtractor()
        chunker = TextChunker(
            chunk_size_words=self.config["chunking"]["chunk_size_words"],
            overlap_words=self.config["chunking"]["overlap_words"],
            min_chunk_words=self.config["chunking"]["min_chunk_words"],
        )

        parsed_records = []
        final_papers = []
        final_chunks = []

        for paper_meta in arxiv_papers:
            source_path = paper_meta["source_path"]
            self.logger.info("Parsing %s", source_path)

            parsed = parser.parse_pdf(source_path)
            cleaned_text = cleaner.clean(parsed["full_text"])

            if self.config["chunking"].get("remove_references", False):
                cleaned_text = cleaner.strip_references(cleaned_text)

            metadata = metadata_extractor.extract_from_parsed_paper(
                parsed_paper=parsed,
                arxiv_meta=paper_meta,
            )

            paper_record = {
                "paper_id": paper_meta["paper_id"],
                "title": metadata["title"],
                "authors": metadata["authors"],
                "year": metadata["year"],
                "abstract": metadata["abstract"],
                "source_file": parsed["file_name"],
                "source_path": parsed["file_path"],
                "domain": "reinforcement learning",
                "subdomain": None,
                "published": paper_meta.get("published"),
                "updated": paper_meta.get("updated"),
                "primary_category": paper_meta.get("primary_category"),
                "categories": paper_meta.get("categories", []),
                "num_pages": parsed["num_pages"],
            }

            parsed_output = {
                "paper_id": paper_record["paper_id"],
                "file_name": parsed["file_name"],
                "num_pages": parsed["num_pages"],
                "pages": parsed["pages"],
                "full_text": parsed["full_text"],
                "cleaned_text": cleaned_text,
            }

            chunk_input = {
                "paper_id": paper_record["paper_id"],
                "cleaned_text": cleaned_text,
                "max_chunks": self.config["indexing"]["max_chunks_per_paper"],
            }

            chunk_records = chunker.build_chunks_for_paper(chunk_input)

            parsed_records.append(parsed_output)
            final_papers.append(paper_record)
            final_chunks.extend(chunk_records)

        self.logger.info("Built %d chunks.", len(final_chunks))

        # 3. Claim extraction
        final_claims = []
        if self.config["claim_extraction"]["enabled"]:
            self.logger.info("Extracting claims from chunks...")
            claim_extractor = ClaimExtractor(
                max_claims_per_chunk=self.config["claim_extraction"]["max_claims_per_chunk"],
                min_claim_chars=self.config["claim_extraction"]["min_claim_chars"],
                max_claim_chars=self.config["claim_extraction"]["max_claim_chars"],
                sentence_split_regex=self.config["claim_extraction"]["sentence_split_regex"],
            )
            final_claims = claim_extractor.extract_claims(final_chunks)
            self.logger.info("Extracted %d claims.", len(final_claims))

        # 4. Save parsed / chunk / claim JSON
        if self.config["indexing"]["save_parsed_json"]:
            for parsed in parsed_records:
                save_json(
                    parsed,
                    str(Path(self.config["paths"]["parsed"]) / f'{parsed["paper_id"]}.json')
                )

        if self.config["indexing"]["save_chunks_json"]:
            chunks_by_paper = {}
            for chunk in final_chunks:
                chunks_by_paper.setdefault(chunk["paper_id"], []).append(chunk)

            for paper_id, chunks in chunks_by_paper.items():
                save_json(
                    chunks,
                    str(Path(self.config["paths"]["chunks"]) / f"{paper_id}_chunks.json")
                )

        if self.config["indexing"].get("save_claims_json", True):
            claims_by_paper = {}
            for claim in final_claims:
                claims_by_paper.setdefault(claim["paper_id"], []).append(claim)

            for paper_id, claims in claims_by_paper.items():
                save_json(
                    claims,
                    str(Path(self.config["paths"]["claims"]) / f"{paper_id}_claims.json")
                )

        # 5. Store in SQLite
        self.logger.info("Storing papers, chunks, and claims in SQLite...")
        db = Database(self.config["paths"]["database"])
        db.initialize("src/storage/schema.sql")

        paper_repo = PaperRepository(db.conn)
        chunk_repo = ChunkRepository(db.conn)
        claim_repo = ClaimRepository(db.conn)

        paper_repo.insert_many(final_papers)
        chunk_repo.insert_many(final_chunks)
        if final_claims:
            claim_repo.insert_many(final_claims)

        run_id = stable_id("indexrun", datetime.utcnow().isoformat())
        db.conn.execute(
            """
            INSERT OR REPLACE INTO indexing_runs (run_id, created_at, num_papers, num_chunks, notes)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                run_id,
                datetime.utcnow().isoformat(),
                len(final_papers),
                len(final_chunks),
                f"Indexing run with {len(final_claims)} claims",
            ),
        )
        db.conn.commit()

        # 6. Embeddings
        self.logger.info("Generating chunk embeddings...")
        embedder = Embedder(self.config["embedding"]["model_name"])

        chunk_texts = [c["text"] for c in final_chunks]
        chunk_ids = [c["chunk_id"] for c in final_chunks]
        chunk_embeddings = embedder.encode_texts(
            chunk_texts,
            batch_size=self.config["embedding"]["batch_size"],
        )

        self.logger.info("Saving FAISS chunk index...")
        chunk_vector_store = FaissVectorStore(dim=chunk_embeddings.shape[1])
        chunk_vector_store.add(chunk_ids, chunk_embeddings)
        chunk_vector_store.save(
            index_path=str(Path(self.config["paths"]["indices"]) / "chunk_index.faiss"),
            ids_path=str(Path(self.config["paths"]["indices"]) / "chunk_index_ids.json"),
        )

        claim_index_path = None
        if final_claims:
            self.logger.info("Generating claim embeddings...")
            claim_texts = [c["claim_text"] for c in final_claims]
            claim_ids = [c["claim_id"] for c in final_claims]
            claim_embeddings = embedder.encode_texts(
                claim_texts,
                batch_size=self.config["embedding"]["batch_size"],
            )

            self.logger.info("Saving FAISS claim index...")
            claim_vector_store = FaissVectorStore(dim=claim_embeddings.shape[1])
            claim_vector_store.add(claim_ids, claim_embeddings)
            claim_vector_store.save(
                index_path=str(Path(self.config["paths"]["indices"]) / "claim_index.faiss"),
                ids_path=str(Path(self.config["paths"]["indices"]) / "claim_index_ids.json"),
            )
            claim_index_path = str(Path(self.config["paths"]["indices"]) / "claim_index.faiss")

        # 7. Save graph scaffold
        self.logger.info("Saving lightweight graph scaffold...")
        graph_store = GraphStore()
        graph_store.add_papers_and_chunks(final_papers, final_chunks)
        graph_store.save(str(Path(self.config["paths"]["indices"]) / "graph.json"))

        db.close()

        result = {
            "run_id": run_id,
            "num_papers": len(final_papers),
            "num_chunks": len(final_chunks),
            "num_claims": len(final_claims),
            "database": self.config["paths"]["database"],
            "chunk_index": str(Path(self.config["paths"]["indices"]) / "chunk_index.faiss"),
            "claim_index": claim_index_path,
            "graph_path": str(Path(self.config["paths"]["indices"]) / "graph.json"),
        }

        self.logger.info("Indexing pipeline complete.")
        return result