from src.utils.config import load_config, ensure_dirs
from src.utils.helpers import save_json
from src.utils.logger import get_logger

from src.ingestion.pdf_parser import PDFParser
from src.ingestion.text_cleaner import TextCleaner
from src.ingestion.chunker import TextChunker

from src.extraction.metadata_extractor import MetadataExtractor
from src.extraction.claim_extractor import ClaimExtractor
from src.extraction.relation_extractor import RelationExtractor

from src.embeddings.embedder import Embedder

from src.storage.metadata_db import MetadataDB
from src.storage.vector_store import VectorStore

from src.retrieval.retriever import Retriever
from src.retrieval.reranker import Reranker
from src.retrieval.graph_retriever import GraphRetriever

from src.agents.planner import QueryPlanner
from src.agents.paper_ranker import PaperRanker
from src.agents.claim_consolidator import ClaimConsolidator
from src.agents.gap_detector import GapDetector
from src.agents.hypothesis_generator import HypothesisGenerator


def main():
    logger = get_logger("research-gap-agent")
    config = load_config()
    ensure_dirs(config)

    logger.info("Loading papers...")
    parser = PDFParser()
    cleaner = TextCleaner()
    chunker = TextChunker(
        chunk_size=config["chunking"]["chunk_size"],
        overlap=config["chunking"]["overlap"]
    )

    raw_papers = parser.parse_folder(config["paths"]["raw_papers"])

    metadata_extractor = MetadataExtractor()
    papers = []
    for paper in raw_papers:
        cleaned_text = cleaner.clean(paper["text"])
        meta = metadata_extractor.extract(cleaned_text, paper["file_name"])
        papers.append({
            "paper_id": paper["paper_id"],
            "file_name": paper["file_name"],
            "title": meta["title"],
            "authors": meta["authors"],
            "year": meta["year"],
            "text": cleaned_text
        })

    chunks = chunker.chunk_papers(papers)

    logger.info("Extracting claims...")
    claim_extractor = ClaimExtractor()
    claims = claim_extractor.extract_claims(chunks)

    logger.info("Building embeddings...")
    embedder = Embedder(config["embedding"]["model_name"])
    chunk_embeddings = embedder.encode_chunks(chunks)

    logger.info("Saving metadata to database...")
    db = MetadataDB(config["paths"]["database"])
    db.initialize("src/storage/schema.sql")
    db.insert_papers(papers)
    db.insert_chunks(chunks)
    db.insert_claims(claims)

    logger.info("Building vector store...")
    vector_store = VectorStore(dim=chunk_embeddings.shape[1])
    vector_store.add_embeddings(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=chunk_embeddings
    )

    chunk_lookup = {c["chunk_id"]: c for c in chunks}
    retriever = Retriever(embedder, vector_store, chunk_lookup)
    reranker = Reranker()

    relation_extractor = RelationExtractor()
    relations = relation_extractor.build_relations(claims[:30])  # limit starter version

    graph_retriever = GraphRetriever()
    graph_retriever.add_claims_and_relations(claims[:30], relations)

    planner = QueryPlanner()
    paper_ranker = PaperRanker()
    consolidator = ClaimConsolidator()
    gap_detector = GapDetector()
    hypothesis_generator = HypothesisGenerator()

    query = "Research gaps in reinforcement learning for computer vision"
    logger.info(f"Running query: {query}")

    plan = planner.plan(query)
    retrieved_chunks = retriever.retrieve(query, top_k=config["retrieval"]["top_k"])
    retrieved_chunks = reranker.rerank(query, retrieved_chunks)
    ranked_papers = paper_ranker.rank(retrieved_chunks)

    retrieved_paper_ids = {item["paper_id"] for item in retrieved_chunks}
    retrieved_claims = [c for c in claims if c["paper_id"] in retrieved_paper_ids]
    retrieved_claims = consolidator.consolidate(retrieved_claims)

    gaps = gap_detector.detect_gaps(query, ranked_papers, retrieved_claims)
    hypothesis = hypothesis_generator.generate(query, gaps)

    results = {
        "query": query,
        "plan": plan,
        "top_papers": ranked_papers,
        "top_claims": retrieved_claims[:10],
        "gaps": gaps,
        "hypothesis": hypothesis
    }

    save_json(results, config["paths"]["results"])
    save_json(gaps, config["paths"]["gaps"])

    logger.info("Done. Results saved.")
    db.close()


if __name__ == "__main__":
    main()