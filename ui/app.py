from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.utils.config import load_config
from src.utils.logger import get_logger
from src.pipelines.query_pipeline import QueryPipeline


st.set_page_config(
    page_title="Research Gap Agent",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
html, body, [class*="css"] {
    background-color: #07111f;
    color: #f8fafc;
}
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at top, rgba(37, 99, 235, 0.16) 0%, rgba(7, 17, 31, 1) 36%),
        linear-gradient(180deg, #08111d 0%, #050b14 100%);
}
[data-testid="stHeader"] {
    background: transparent;
}
.block-container {
    max-width: 980px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: visible;}

h1, h2, h3, h4, h5, h6,
p, li, span, label, div {
    color: #f8fafc !important;
}

.main-title {
    text-align: center;
    font-size: 2.7rem;
    font-weight: 800;
    color: #ffffff !important;
    margin-bottom: 0.35rem;
}
.sub-title {
    text-align: center;
    font-size: 1rem;
    color: #c7d5e7 !important;
    margin-bottom: 2rem;
}

.search-card,
.section-card,
.answer-card {
    background: rgba(15, 23, 42, 0.82) !important;
    border: 1px solid rgba(120, 140, 170, 0.22) !important;
    border-radius: 20px !important;
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.26);
    backdrop-filter: blur(12px);
}
.search-card {
    padding: 1rem 1rem 0.9rem 1rem;
    margin-bottom: 1rem;
}
.section-card {
    padding: 1rem 1rem 0.6rem 1rem;
    margin-top: 1rem;
}
.answer-card {
    padding: 1rem 1.1rem;
    margin-top: 1rem;
}

[data-testid="stTextInput"] input {
    background: #ffffff !important;
    color: #111827 !important;
    border: 1px solid rgba(203, 213, 225, 0.9) !important;
    border-radius: 14px !important;
}
[data-testid="stTextInput"] input::placeholder {
    color: #6b7280 !important;
    opacity: 1 !important;
}

.stButton > button {
    background: rgba(37, 99, 235, 0.92) !important;
    color: #ffffff !important;
    border: 1px solid rgba(96, 165, 250, 0.28) !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    box-shadow: none !important;
}
.stButton > button:hover {
    background: rgba(37, 99, 235, 1) !important;
    color: #ffffff !important;
}

.suggestion-panel {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(120, 140, 170, 0.18);
    border-radius: 16px;
    padding: 0.35rem 0.4rem 0.2rem 0.4rem;
    margin-top: 0.55rem;
    backdrop-filter: blur(14px);
}
.suggestion-caption,
.search-hint {
    color: #c7d5e7 !important;
    font-size: 0.88rem;
}
.suggestion-panel div.stButton > button {
    width: 100%;
    text-align: left;
    background: rgba(255, 255, 255, 0.05) !important;
    color: #f8fafc !important;
    border: 1px solid rgba(120, 140, 170, 0.12) !important;
    border-radius: 10px !important;
    box-shadow: none !important;
    padding: 0.48rem 0.7rem !important;
}
.suggestion-panel div.stButton > button:hover {
    background: rgba(255, 255, 255, 0.1) !important;
    color: #ffffff !important;
}

.metric-card {
    background: rgba(15, 23, 42, 0.86) !important;
    border: 1px solid rgba(120, 140, 170, 0.22) !important;
    border-radius: 16px !important;
    padding: 0.9rem 1rem;
    text-align: center;
}
.metric-title {
    color: #c7d5e7 !important;
    font-size: 0.9rem;
    margin-bottom: 0.25rem;
}
.metric-value {
    color: #ffffff !important;
    font-size: 1.55rem;
    font-weight: 700;
}

details {
    background: rgba(15, 23, 42, 0.72) !important;
    border: 1px solid rgba(120, 140, 170, 0.14) !important;
    border-radius: 14px !important;
    padding: 0.18rem 0.35rem !important;
    overflow: hidden;
}
summary {
    background: rgba(255, 255, 255, 0.02) !important;
    color: #f8fafc !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
}
summary:hover {
    background: rgba(255, 255, 255, 0.08) !important;
    color: #ffffff !important;
}
details[open] {
    background: rgba(15, 23, 42, 0.84) !important;
}
details[open] summary {
    background: rgba(255, 255, 255, 0.1) !important;
    color: #ffffff !important;
}
details summary,
details summary * {
    color: #f8fafc !important;
}

.gap-highlight {
    background: rgba(255, 255, 255, 0.04) !important;
    border-left: 4px solid rgba(96, 165, 250, 0.9) !important;
    border-radius: 10px !important;
    padding: 0.85rem 0.9rem;
    margin-bottom: 0.9rem;
    color: #f8fafc !important;
}
.hypothesis-box {
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid rgba(96, 165, 250, 0.2) !important;
    border-radius: 12px !important;
    padding: 0.8rem 0.9rem;
    margin-top: 0.8rem;
    color: #f8fafc !important;
}

.score-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 0.75rem;
    margin-top: 0.5rem;
    margin-bottom: 0.75rem;
}
.score-card {
    background: rgba(255, 255, 255, 0.03) !important;
    border: 1px solid rgba(120, 140, 170, 0.14) !important;
    border-radius: 14px !important;
    padding: 0.7rem 0.8rem;
}
.score-label {
    color: #c7d5e7 !important;
    font-size: 0.82rem;
    margin-bottom: 0.2rem;
}
.score-value {
    color: #ffffff !important;
    font-size: 1.05rem;
    font-weight: 700;
}

[data-testid="stDataFrame"] {
    background: rgba(15, 23, 42, 0.78) !important;
    border: 1px solid rgba(120, 140, 170, 0.16) !important;
    border-radius: 12px !important;
    overflow: hidden;
}
[data-testid="stAlert"] {
    background: rgba(15, 23, 42, 0.82) !important;
    color: #f8fafc !important;
    border: 1px solid rgba(120, 140, 170, 0.18) !important;
    border-radius: 12px !important;
}
a {
    color: #93c5fd !important;
    text-decoration: none;
}
a:hover {
    color: #bfdbfe !important;
    text-decoration: underline;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_config():
    return load_config("config/config.yaml")


def run_pipeline(query: str) -> dict:
    config = get_config()
    logger = get_logger("streamlit_ui", config["paths"]["logs"])
    pipeline = QueryPipeline(config=config, logger=logger)
    try:
        return pipeline.run(query)
    finally:
        pipeline.close()


def render_score_cards(scores: Dict) -> None:
    if not scores:
        return

    label_map = {
        "query_relevance_score": "Query Relevance",
        "evidence_strength_score": "Evidence Strength",
        "cross_paper_consistency_score": "Cross-paper Consistency",
        "confidence_score": "Overall Confidence",
    }

    html = ['<div class="score-grid">']
    for key, value in scores.items():
        label = label_map.get(key, key.replace("_", " ").title())
        html.append(
            f"""
            <div class="score-card">
                <div class="score-label">{label}</div>
                <div class="score-value">{value}</div>
            </div>
            """
        )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def find_hypothesis_for_gap(hypotheses: List[Dict], gap_statement: str) -> Optional[Dict]:
    for h in hypotheses:
        if h.get("gap_statement") == gap_statement:
            return h
    return None


def trigger_search(query_text: str) -> None:
    q = (query_text or "").strip()
    if not q:
        return
    st.session_state["query"] = q
    with st.spinner("Analyzing literature..."):
        st.session_state["last_result"] = run_pipeline(q)


if "query" not in st.session_state:
    st.session_state["query"] = ""

if "last_result" not in st.session_state:
    st.session_state["last_result"] = None


st.markdown('<div class="main-title">🔎 Research Gap Agent</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Query-adaptive scientific literature analysis for research papers</div>',
    unsafe_allow_html=True
)

example_queries = [
    "top papers in reinforcement learning",
    "top papers in multi agent reinforcement learning",
    "top papers in offline reinforcement learning",
    "common methods in multi agent reinforcement learning",
    "research gaps in multi agent reinforcement learning",
    "what contradictions exist in multi agent reinforcement learning",
]

st.markdown('<div class="search-card">', unsafe_allow_html=True)

with st.form("search_form", clear_on_submit=False):
    query = st.text_input(
        "Search",
        value=st.session_state["query"],
        placeholder="Ask about papers, gaps, contradictions, summaries, or cross-paper themes...",
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button("Search", use_container_width=True)

st.markdown(
    '<div class="search-hint">Press Enter to search • Suggestions filter as you type</div>',
    unsafe_allow_html=True
)

query_lower = (query or "").strip().lower()
filtered_examples = [
    q for q in example_queries
    if not query_lower or query_lower in q.lower()
][:6]

if filtered_examples:
    st.markdown('<div class="suggestion-panel">', unsafe_allow_html=True)
    st.markdown('<div class="suggestion-caption">Suggested queries</div>', unsafe_allow_html=True)

    for idx, suggestion in enumerate(filtered_examples):
        if st.button(suggestion, key=f"suggestion_{idx}", use_container_width=True):
            trigger_search(suggestion)
            st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

if submitted and query.strip():
    trigger_search(query.strip())

result = st.session_state["last_result"]

if result:
    top_papers = result.get("top_papers", [])
    top_claims = result.get("top_claims", [])
    top_chunks = result.get("top_chunks", [])
    gaps = result.get("gaps", [])
    hypotheses = result.get("hypotheses", [])
    synthesis = result.get("synthesis", [])
    relation_paths = result.get("relation_paths", [])
    summary = result.get("answer_summary", "")
    plan = result.get("plan", {})

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-title">Top Papers</div><div class="metric-value">{len(top_papers)}</div></div>',
            unsafe_allow_html=True
        )
    with c2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-title">Relation Paths</div><div class="metric-value">{len(relation_paths)}</div></div>',
            unsafe_allow_html=True
        )
    with c3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-title">Detected Gaps</div><div class="metric-value">{len(gaps)}</div></div>',
            unsafe_allow_html=True
        )

    if summary:
        st.markdown('<div class="answer-card">', unsafe_allow_html=True)
        st.subheader("Answer")
        st.write(summary)
        st.markdown('</div>', unsafe_allow_html=True)

    if plan.get("show_top_papers") and top_papers:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Top Papers")
        for i, paper in enumerate(top_papers, start=1):
            title = paper.get("title") or paper.get("paper_id")
            with st.expander(f"{i}. {title}"):
                st.markdown(f"**Paper ID:** {paper.get('paper_id')}")
                st.markdown(f"**Year:** {paper.get('year')}")
                st.markdown(f"**Score:** {round(paper.get('score', 0.0), 3)}")
                st.markdown(f"**Paper Confidence:** {paper.get('paper_confidence')}")
                st.markdown(f"**Domain:** {paper.get('domain')}")
                st.markdown(f"**Subdomain:** {paper.get('subdomain')}")
                if paper.get("paper_url"):
                    st.markdown(f"**Paper Link:** [Abstract Page]({paper.get('paper_url')})")
                if paper.get("pdf_url"):
                    st.markdown(f"**PDF:** [Open PDF]({paper.get('pdf_url')})")
                if paper.get("abstract"):
                    st.markdown(f"**Abstract:** {paper.get('abstract')}")
        st.markdown('</div>', unsafe_allow_html=True)

    elif plan.get("show_top_papers") and not top_papers:
        st.info("No strongly matching papers were found in the current indexed corpus for this query.")

    if plan.get("show_claims") and top_claims:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Top Supporting Claims")
        claim_rows = []
        for c in top_claims:
            claim_rows.append({
                "paper_id": c.get("paper_id"),
                "claim_type": c.get("claim_type"),
                "confidence": c.get("confidence"),
                "retrieval_score": c.get("retrieval_score"),
                "claim_text": c.get("claim_text"),
            })
        st.dataframe(pd.DataFrame(claim_rows), use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)

    if plan.get("show_chunks") and top_chunks:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Top Chunks")
        for i, chunk in enumerate(top_chunks, start=1):
            with st.expander(f"{i}. {chunk.get('paper_id')} | chunk {chunk.get('chunk_index')}"):
                st.markdown(f"**Paper ID:** {chunk.get('paper_id')}")
                st.markdown(f"**Chunk Index:** {chunk.get('chunk_index')}")
                if chunk.get("retrieval_score") is not None:
                    st.markdown(f"**Score:** {round(chunk.get('retrieval_score', 0.0), 3)}")
                st.write(chunk.get("text"))
        st.markdown('</div>', unsafe_allow_html=True)

    if plan.get("show_synthesis") and synthesis:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Cross-paper Synthesis")
        for item in synthesis:
            st.markdown(f"- **{item.get('theme')}** — {item.get('summary')}")
        st.markdown('</div>', unsafe_allow_html=True)

    if plan.get("show_relation_paths") and relation_paths:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Relation Reasoning")
        for i, rel in enumerate(relation_paths, start=1):
            heading = rel.get("relation_type", "relation").replace("_", " ").title()
            theme = rel.get("theme")
            if theme:
                heading = f"{heading} — {theme.title()}"
            with st.expander(f"{i}. {heading}"):
                st.markdown(f"**Summary:** {rel.get('summary')}")
                st.markdown(f"**Supported by papers:** {rel.get('paper_count')}")
                papers = rel.get("papers", [])
                if papers:
                    st.markdown(f"**Paper IDs:** {', '.join(papers)}")
                st.markdown("**Evidence:**")
                for ev in rel.get("evidence", [])[:5]:
                    st.markdown(
                        f"- ({ev.get('paper_id')}) [{ev.get('claim_type')}] {ev.get('claim_text')}"
                    )
        st.markdown('</div>', unsafe_allow_html=True)

    if plan.get("show_gaps") and gaps:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Detected Research Gaps")

        for i, gap in enumerate(gaps, start=1):
            hypothesis = find_hypothesis_for_gap(hypotheses, gap.get("gap_statement"))

            with st.expander(f"{i}. {gap.get('gap_statement')}"):
                st.markdown(
                    f'<div class="gap-highlight"><strong>Gap Statement:</strong> {gap.get("gap_statement")}</div>',
                    unsafe_allow_html=True
                )
                st.markdown(f"**Gap Type:** {gap.get('gap_type')}")
                st.markdown(f"**Why this gap exists:** {gap.get('explanation')}")
                st.markdown(f"**Supported by papers:** {gap.get('supporting_paper_count')}")
                st.markdown(f"**Confidence:** {gap.get('confidence')}")

                st.markdown("**Scores**")
                render_score_cards(gap.get("scores", {}))

                st.markdown("**Supporting Evidence:**")
                for ev in gap.get("evidence", [])[:5]:
                    st.markdown(
                        f"- ({ev.get('paper_id')}) [{ev.get('claim_type')}] {(ev.get('claim_text') or ev.get('text') or '')}"
                    )

                if hypothesis:
                    st.markdown(
                        f'''
                        <div class="hypothesis-box">
                            <strong>Evidence-backed Future Direction</strong><br>
                            {hypothesis.get("hypothesis")}<br><br>
                            <strong>Confidence:</strong> {hypothesis.get("confidence")}
                        </div>
                        ''',
                        unsafe_allow_html=True
                    )

        st.markdown('</div>', unsafe_allow_html=True)

else:
    st.info("Enter a query or choose a suggestion, then press Enter or Search.")