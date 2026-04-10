CREATE TABLE IF NOT EXISTS papers (
    paper_id TEXT PRIMARY KEY,
    title TEXT,
    authors TEXT,
    year INTEGER,
    abstract TEXT,
    source_file TEXT,
    source_path TEXT,
    domain TEXT,
    subdomain TEXT,
    published TEXT,
    updated TEXT,
    primary_category TEXT,
    categories TEXT,
    num_pages INTEGER
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    section_name TEXT,
    text TEXT NOT NULL,
    word_count INTEGER,
    FOREIGN KEY (paper_id) REFERENCES papers(paper_id)
);

CREATE TABLE IF NOT EXISTS claims (
    claim_id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    chunk_index INTEGER,
    claim_text TEXT NOT NULL,
    normalized_claim TEXT,
    claim_type TEXT,
    confidence REAL,
    sentence_index INTEGER,
    evidence_text TEXT,
    extraction_method TEXT,
    FOREIGN KEY (paper_id) REFERENCES papers(paper_id),
    FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id)
);

CREATE TABLE IF NOT EXISTS indexing_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    num_papers INTEGER,
    num_chunks INTEGER,
    notes TEXT
);