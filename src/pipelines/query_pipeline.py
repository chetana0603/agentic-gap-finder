from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, List

from src.storage.db import Database
from src.storage.repositories import PaperRepository, ChunkRepository
from src.storage.claim_repository import ClaimRepository
from src.storage.vector_store import FaissVectorStore

from src.embeddings.embedder import Embedder

from src.retrieval.query_classifier import QueryClassifier
from src.retrieval.domain_router import DomainRouter
from src.retrieval.retrieval_planner import RetrievalPlanner
from src.retrieval.claim_retriever import ClaimRetriever
from src.retrieval.chunk_retriever import ChunkRetriever
from src.retrieval.graph_retriever import GraphRetriever
from src.retrieval.reranker import Reranker
from src.retrieval.paper_ranker import PaperRanker

from src.reasoning.claim_consolidator import ClaimConsolidator
from src.reasoning.evidence_aggregator import EvidenceAggregator
from src.reasoning.gap_detector import GapDetector
from src.reasoning.confidence_scorer import ConfidenceScorer
from src.reasoning.hypothesis_generator import HypothesisGenerator
from src.reasoning.synthesis_agent import SynthesisAgent
from src.reasoning.relation_formatter import RelationFormatter
from src.reasoning.contradiction_filter import ContradictionFilter
from src.reasoning.theme_normalizer import ThemeNormalizer


class QueryPipeline:
    """
    Planner-first orchestration layer.

    Supported paths:
    A -> paper_retrieval
    B -> paper_understanding
    C -> cross_paper_synthesis
    D -> gap_discovery
    E -> relation_reasoning

    Note:
    Concept / semantic definition path is intentionally omitted.
    """

    GAP_CHUNK_KEYWORDS = [
        "limitation",
        "limitations",
        "future work",
        "future direction",
        "open challenge",
        "challenge",
        "not addressed",
        "not explored",
        "remains unclear",
        "difficult",
        "does not scale",
        "generalization",
        "transfer",
        "robustness",
        "real-world",
        "sim-to-real",
        "communication overhead",
        "sample efficiency",
        "restricted evaluation",
        "benchmark limitation",
        "non-stationary",
        "unstable",
    ]

    def __init__(self, config: dict, logger) -> None:
        self.config = config
        self.logger = logger

        self.db = Database(self.config["paths"]["database"])

        self.paper_repo = PaperRepository(self.db.conn)
        self.chunk_repo = ChunkRepository(self.db.conn)
        self.claim_repo = ClaimRepository(self.db.conn)

        self.embedder = Embedder(self.config["embedding"]["model_name"])

        indices_dir = Path(self.config["paths"]["indices"])
        self.chunk_vector_store = FaissVectorStore.load(
            str(indices_dir / "chunk_index.faiss"),
            str(indices_dir / "chunk_index_ids.json"),
        )
        self.claim_vector_store = FaissVectorStore.load(
            str(indices_dir / "claim_index.faiss"),
            str(indices_dir / "claim_index_ids.json"),
        )

        self.classifier = QueryClassifier()
        self.router = DomainRouter()
        self.retrieval_planner = RetrievalPlanner()

        self.claim_retriever = ClaimRetriever(
            self.embedder,
            self.claim_vector_store,
            self.claim_repo,
        )
        self.chunk_retriever = ChunkRetriever(
            self.embedder,
            self.chunk_vector_store,
            self.chunk_repo,
        )
        self.graph_retriever = GraphRetriever()
        self.reranker = Reranker()
        self.paper_ranker = PaperRanker()

        self.claim_consolidator = ClaimConsolidator()
        self.evidence_aggregator = EvidenceAggregator()
        self.gap_detector = GapDetector()
        self.confidence_scorer = ConfidenceScorer()
        self.hypothesis_generator = HypothesisGenerator()
        self.synthesis_agent = SynthesisAgent()
        self.relation_formatter = RelationFormatter()
        self.contradiction_filter = ContradictionFilter()
        self.theme_normalizer = ThemeNormalizer()

    def run(self, query: str) -> dict:
        self.logger.info("Running query pipeline for: %s", query)

        plan = self.classifier.classify(query)
        route = self.router.route(query)
        plan["subdomain"] = route["subdomain"]

        retrieval_plan = self.retrieval_planner.plan(plan["intent"])

        raw_claims: List[Dict] = []
        raw_chunks: List[Dict] = []

        if retrieval_plan.get("use_claims", False):
            raw_claims = self.claim_retriever.retrieve(
                query,
                top_k=retrieval_plan.get("top_k_claims", 20),
            )
            raw_claims = self.reranker.rerank_claims(query, raw_claims)
            raw_claims = self.claim_consolidator.consolidate(raw_claims)

        if retrieval_plan.get("use_chunks", False):
            raw_chunks = self.chunk_retriever.retrieve(
                query,
                top_k=retrieval_plan.get("top_k_chunks", 20),
            )
            raw_chunks = self.reranker.rerank_chunks(query, raw_chunks)

        filtered_claims = self._filter_claims_by_subdomain(raw_claims, route["keywords"])
        filtered_chunks = self._filter_chunks_by_subdomain(raw_chunks, route["keywords"])

        if retrieval_plan.get("use_graph", False):
            filtered_claims = self.graph_retriever.expand(filtered_claims)

        claims_for_reasoning = filtered_claims if filtered_claims else raw_claims
        chunks_for_reasoning = filtered_chunks if filtered_chunks else raw_chunks

        top_papers = self._rank_papers(
            claims_for_reasoning,
            chunks_for_reasoning,
            query_subdomain=route["subdomain"],
            query=query,
        )

        # -------------------------
        # A. Paper retrieval
        # -------------------------
        if plan["intent"] == "paper_retrieval":
            return {
                "query": query,
                "answer_summary": self._build_answer_summary(
                    plan, top_papers, [], [], query, route["subdomain"]
                ),
                "plan": plan,
                "retrieval_plan": retrieval_plan,
                "top_papers": top_papers,
                "top_claims": [],
                "top_chunks": [],
                "grouped_evidence": [],
                "synthesis": [],
                "gaps": [],
                "hypotheses": [],
                "relation_paths": [],
            }

        # -------------------------
        # B. Paper understanding
        # -------------------------
        if plan["intent"] == "paper_understanding":
            return {
                "query": query,
                "answer_summary": self._build_answer_summary(
                    plan, top_papers, [], [], query, route["subdomain"]
                ),
                "plan": plan,
                "retrieval_plan": retrieval_plan,
                "top_papers": top_papers[:5],
                "top_claims": [],
                "top_chunks": chunks_for_reasoning[:8],
                "grouped_evidence": [],
                "synthesis": [],
                "gaps": [],
                "hypotheses": [],
                "relation_paths": [],
            }

        # -------------------------
        # C. Cross-paper synthesis
        # -------------------------
        if plan["intent"] == "cross_paper_synthesis":
            normalized_claims = self.theme_normalizer.normalize(claims_for_reasoning)
            grouped_evidence = self.evidence_aggregator.aggregate(normalized_claims)
            synthesis = self.synthesis_agent.synthesize(grouped_evidence)

            return {
                "query": query,
                "answer_summary": self._build_answer_summary(
                    plan, top_papers, [], [], query, route["subdomain"]
                ),
                "plan": plan,
                "retrieval_plan": retrieval_plan,
                "top_papers": top_papers[:6],
                "top_claims": [],
                "top_chunks": [],
                "grouped_evidence": grouped_evidence[:10],
                "synthesis": synthesis,
                "gaps": [],
                "hypotheses": [],
                "relation_paths": [],
            }

        # -------------------------
        # E. Relation reasoning
        # -------------------------
        if plan["intent"] == "relation_reasoning":
            relation_paths = self.relation_formatter.build_paths(
                claims_for_reasoning)

            return {
                "query": query,
                "answer_summary": self._build_answer_summary(
                    plan, top_papers, [], relation_paths, query, route["subdomain"]
                ),
                "plan": plan,
                "retrieval_plan": retrieval_plan,
                "top_papers": top_papers[:8],
                "top_claims": [],
                "top_chunks": [],
                "grouped_evidence": [],
                "synthesis": [],
                "gaps": [],
                "hypotheses": [],
                "relation_paths": relation_paths,
            }

        # -------------------------
        # D. Gap discovery
        # -------------------------
        if plan["intent"] == "gap_discovery":
            chunk_gap_signals = self._extract_gap_signals_from_chunks(chunks_for_reasoning)
            mixed_gap_evidence = claims_for_reasoning + chunk_gap_signals

            non_contradiction_items, contradiction_items = self.contradiction_filter.split(
                mixed_gap_evidence
            )
            normalized_items = self.theme_normalizer.normalize(non_contradiction_items)

            gap_evidence_groups = self.evidence_aggregator.aggregate(normalized_items)
            gaps = self.gap_detector.detect(gap_evidence_groups)
            gaps = self.confidence_scorer.score(gaps, query)
            hypotheses = self.hypothesis_generator.generate(gaps) if gaps else []

            return {
                "query": query,
                "answer_summary": self._build_answer_summary(
                    plan, top_papers, gaps, [], query, route["subdomain"]
                ),
                "plan": plan,
                "retrieval_plan": retrieval_plan,
                "top_papers": top_papers[:8],
                "top_claims": [],
                "top_chunks": [],
                "grouped_evidence": gap_evidence_groups[:10],
                "synthesis": [],
                "gaps": gaps,
                "hypotheses": hypotheses,
                "relation_paths": [],
                "contradiction_evidence_count": len(contradiction_items),
            }

        # Fallback
        return {
            "query": query,
            "answer_summary": "I retrieved the most relevant literature evidence for your query.",
            "plan": plan,
            "retrieval_plan": retrieval_plan,
            "top_papers": top_papers[:8],
            "top_claims": [],
            "top_chunks": [],
            "grouped_evidence": [],
            "synthesis": [],
            "gaps": [],
            "hypotheses": [],
            "relation_paths": [],
        }

    def close(self) -> None:
        self.db.close()

    def _extract_gap_signals_from_chunks(self, chunks: List[Dict]) -> List[Dict]:
        signals: List[Dict] = []

        for chunk in chunks or []:
            text = (chunk.get("text") or "").strip()
            lower = text.lower()

            if not text:
                continue

            if not any(k in lower for k in self.GAP_CHUNK_KEYWORDS):
                continue

            claim_type = self._infer_gap_claim_type(lower)
            theme_hint = self._infer_theme_hint(lower)

            signals.append({
                "paper_id": chunk.get("paper_id"),
                "claim_text": text,
                "text": text,
                "claim_type": claim_type,
                "retrieval_score": chunk.get("retrieval_score", 0.0),
                "confidence": 0.72,
                "theme_hint": theme_hint,
                "source": "chunk_gap_signal",
                "chunk_index": chunk.get("chunk_index"),
            })

        return signals

    def _infer_gap_claim_type(self, lower_text: str) -> str:
        if "future work" in lower_text or "future direction" in lower_text:
            return "future_work"
        if "challenge" in lower_text or "open problem" in lower_text:
            return "open_challenge"
        return "limitation"

    def _infer_theme_hint(self, lower_text: str) -> str:
        if any(k in lower_text for k in ["generalization", "transfer", "unseen", "domain shift"]):
            return "generalization"
        if any(k in lower_text for k in ["robust", "non-stationary", "stability", "unstable"]):
            return "robustness"
        if any(k in lower_text for k in ["scale", "scalability", "large-scale", "more agents"]):
            return "scalability"
        if any(k in lower_text for k in ["sample efficiency", "training cost", "many interactions"]):
            return "sample_efficiency"
        if any(k in lower_text for k in ["interpretability", "explainability", "black-box"]):
            return "interpretability"
        if any(k in lower_text for k in ["real-world", "deployment", "sim-to-real"]):
            return "real_world_validation"
        if any(k in lower_text for k in ["coordination", "communication", "credit assignment"]):
            return "coordination"
        if any(k in lower_text for k in ["benchmark", "restricted evaluation", "few environments"]):
            return "benchmark_limitations"
        return "unresolved_generic"

    def _rank_papers(
        self,
        claims: List[Dict],
        chunks: List[Dict],
        query_subdomain: str | None = None,
        query: str = "",
    ) -> List[Dict]:
        ranked = (
            self.paper_ranker.rank_from_claims(claims, top_k=20)
            if claims
            else self.paper_ranker.rank_from_chunks(chunks, top_k=20)
        )

        enriched: List[Dict] = []

        for item in ranked:
            paper_id = item.get("paper_id")
            paper = self.paper_repo.get_by_id(paper_id) if paper_id else None

            title = self._clean_title(
                paper.get("title") if paper else None,
                paper_id or "unknown-paper",
            )
            abstract = paper.get("abstract") if paper else None
            domain = paper.get("domain") if paper else None
            subdomain = paper.get("subdomain") if paper else None
            year = paper.get("year") if paper else None

            if not year or self._year_looks_inconsistent(year, paper_id):
                inferred_year = self._infer_year_from_arxiv_id(paper_id)
                if inferred_year:
                    year = inferred_year

            if not subdomain:
                subdomain = self.paper_ranker.infer_subdomain(title or "", abstract or "")

            if self.paper_ranker.is_bad_title(title):
                continue

            adjustment = self.paper_ranker.broad_query_adjustment(
                query=query,
                subdomain=subdomain,
                title=title or "",
                abstract=abstract or "",
            )

            score = float(item.get("score", 0.0) or 0.0) + adjustment
            support_count = int(item.get("support_count", 1) or 1)

            paper_confidence = self.paper_ranker.compute_paper_confidence(
            score=score,
            support_count=support_count,
            title=title or "",
            abstract=abstract or "",
            subdomain=subdomain,
            query_subdomain=query_subdomain,
            )

            enriched.append({
                **item,
                "paper_id": paper_id,
                "title": title,
                "paper_url": self._build_arxiv_abs_url(paper_id) if paper_id else None,
                "pdf_url": self._build_arxiv_pdf_url(paper_id) if paper_id else None,
                "year": year,
                "abstract": abstract,
                "domain": domain or "reinforcement learning",
                "subdomain": subdomain,
                "score": score,
                "paper_confidence": paper_confidence,
            })

        enriched.sort(
            key=lambda x: (
                float(x.get("score", 0.0) or 0.0),
                float(x.get("paper_confidence", 0.0) or 0.0),
                int(x.get("support_count", 0) or 0),
                int(x.get("year", 0) or 0),
            ),
            reverse=True,
        )
        return enriched[:10]

    def _filter_claims_by_subdomain(self, claims: List[Dict], keywords: List[str]) -> List[Dict]:
        if not keywords:
            return claims

        filtered = []
        for claim in claims:
            text = (claim.get("claim_text") or "").lower()
            if any(k in text for k in keywords):
                filtered.append(claim)
        return filtered

    def _filter_chunks_by_subdomain(self, chunks: List[Dict], keywords: List[str]) -> List[Dict]:
        if not keywords:
            return chunks

        filtered = []
        for chunk in chunks:
            text = (chunk.get("text") or "").lower()
            if any(k in text for k in keywords):
                filtered.append(chunk)
        return filtered

    def _build_arxiv_abs_url(self, paper_id: str) -> str:
        clean_id = re.sub(r"v\d+$", "", paper_id)
        return f"https://arxiv.org/abs/{clean_id}"

    def _build_arxiv_pdf_url(self, paper_id: str) -> str:
        clean_id = re.sub(r"v\d+$", "", paper_id)
        return f"https://arxiv.org/pdf/{clean_id}.pdf"

    def _clean_title(self, title: str | None, fallback_id: str) -> str:
        if not title:
            return fallback_id

        t = re.sub(r"\s+", " ", title).strip()

        bad_patterns = [
            "published as a conference paper",
            "discussion and future work",
            "introduction",
            "section ",
            "algorithm ",
            "table ",
            "figure ",
        ]

        if any(p in t.lower() for p in bad_patterns):
            return fallback_id

        if len(t.split()) < 4:
            return fallback_id

        if len(t) > 220:
            return fallback_id

        return t

    def _infer_year_from_arxiv_id(self, paper_id: str | None) -> int | None:
        if not paper_id:
            return None
        m = re.match(r"(\d{2})(\d{2})\.\d+", paper_id)
        if not m:
            return None
        yy = int(m.group(1))
        return 2000 + yy

    def _year_looks_inconsistent(self, year: int | None, paper_id: str | None) -> bool:
        inferred = self._infer_year_from_arxiv_id(paper_id)
        if not inferred or not year:
            return False
        return abs(int(year) - inferred) > 1

    def _build_answer_summary(
        self,
        plan: Dict,
        top_papers: List[Dict],
        gaps: List[Dict],
        relation_paths: List[Dict],
        query: str,
        subdomain: str,
    ) -> str:
        if plan["intent"] == "paper_retrieval":
            if top_papers:
                return f"I found {len(top_papers)} papers most relevant to your query."
            return "I could not find strong paper matches in the current indexed corpus."

        if plan["intent"] == "paper_understanding":
            return "I retrieved the most relevant paper-level evidence for your question."

        if plan["intent"] == "cross_paper_synthesis":
            return "I synthesized recurring themes that appear across multiple papers."

        if plan["intent"] == "gap_discovery":
            if gaps:
                return f"I identified {len(gaps)} evidence-backed research gaps."
            return "I found relevant papers, but not enough recurring refined evidence to form strong cross-paper gaps."

        if plan["intent"] == "relation_reasoning":
            if relation_paths:
                return "I identified support, contradiction, or extension evidence paths across the retrieved papers."
            return "I retrieved relevant evidence, but could not form strong relation paths."

        return "I retrieved the most relevant literature evidence for your query."