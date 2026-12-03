# Agentic Research Gap Detector

A research prototype that helps users synthesize findings across scientific papers and trace suggested research gaps back to supporting sources.

## Architecture

1. Route a literature question to the appropriate workflow, such as retrieval, synthesis or gap discovery.
2. Retrieve paper chunks and normalized claims using FAISS and filter by SQLite metadata.
3. Rerank evidence and group related claims across papers.
4. Present a synthesis, candidate gaps or hypotheses in Streamlit with links back to the supporting evidence.

## Example use

Ask “Where do the methods described in these papers disagree, and what comparison could resolve that disagreement?” A reviewable result should include a candidate gap, the claims and papers that support it, and a follow-up experiment or comparison. Verify the citations against the source papers before using the output in a literature review.

## Reproduce an example

Choose a small corpus you have permission to share, build its chunk and claim indexes, then run a literature query against it. This draft is ready for a confirmed dependency installation command, index-build command, Streamlit entry point and sample corpus once those paths are verified. Add a screenshot that shows the answer beside its supporting claims.

## Limitations

Coverage depends on the indexed papers and retrieved evidence. A candidate gap is a starting point for literature review and may already be addressed by papers outside the corpus.
