from __future__ import annotations

import re
from typing import Any

from src.extraction.claim_schema import Claim
from src.extraction.claim_normalizer import ClaimNormalizer


class ClaimExtractor:
    """
    Research-paper-oriented heuristic claim extractor.

    It extracts:
    - method claims
    - result/performance claims
    - limitation claims
    - observation claims
    - future work claims

    Later, this can be replaced with an LLM extractor while preserving the same output schema.
    """

    METHOD_CUES = [
        "we propose",
        "we present",
        "we introduce",
        "we develop",
        "we design",
        "our method",
        "our framework",
        "our approach",
        "this paper proposes",
        "this work proposes",
        "we formulate",
        "we build",
    ]

    RESULT_CUES = [
        "outperforms",
        "improves",
        "achieves",
        "results show",
        "we show that",
        "we demonstrate",
        "we find that",
        "significantly better",
        "higher than",
        "lower than",
        "more efficient",
        "state-of-the-art",
        "sota",
    ]

    LIMITATION_CUES = [
        "however",
        "limited by",
        "limitation",
        "challenge",
        "difficult",
        "fails to",
        "does not generalize",
        "computationally expensive",
        "high variance",
        "sample inefficient",
        "suffers from",
        "bottleneck",
    ]

    OBSERVATION_CUES = [
        "we observe",
        "it is observed",
        "we note that",
        "analysis shows",
        "empirically",
        "in practice",
        "we notice",
    ]

    FUTURE_WORK_CUES = [
        "future work",
        "in future",
        "can be extended",
        "remains unexplored",
        "open problem",
        "promising direction",
        "interesting direction",
    ]

    EXCLUDE_PATTERNS = [
        r"^figure\s+\d+",
        r"^table\s+\d+",
        r"^algorithm\s+\d+",
        r"^appendix",
        r"^references",
        r"^keywords",
        r"^authors?",
    ]

    def __init__(
        self,
        max_claims_per_chunk: int = 5,
        min_claim_chars: int = 40,
        max_claim_chars: int = 500,
        sentence_split_regex: str = r"(?<=[.!?])\s+",
    ) -> None:
        self.max_claims_per_chunk = max_claims_per_chunk
        self.min_claim_chars = min_claim_chars
        self.max_claim_chars = max_claim_chars
        self.sentence_split_regex = sentence_split_regex
        self.normalizer = ClaimNormalizer()

    def split_sentences(self, text: str) -> list[str]:
        sentences = re.split(self.sentence_split_regex, text)
        cleaned = []
        for s in sentences:
            s = re.sub(r"\s+", " ", s).strip()
            if s:
                cleaned.append(s)
        return cleaned

    def is_valid_sentence(self, sentence: str) -> bool:
        if len(sentence) < self.min_claim_chars:
            return False

        if len(sentence) > self.max_claim_chars:
            return False

        lowered = sentence.lower().strip()

        for pattern in self.EXCLUDE_PATTERNS:
            if re.match(pattern, lowered):
                return False

        word_count = len(sentence.split())
        if word_count < 7:
            return False

        # Avoid citation-only or reference-heavy fragments
        if re.fullmatch(r"[\[\]0-9,\-\s]+", sentence):
            return False

        return True

    def classify_claim_type(self, sentence: str) -> tuple[str | None, float]:
        s = sentence.lower()

        if any(cue in s for cue in self.METHOD_CUES):
            return "method", 0.88

        if any(cue in s for cue in self.RESULT_CUES):
            return "result", 0.91

        if any(cue in s for cue in self.LIMITATION_CUES):
            return "limitation", 0.80

        if any(cue in s for cue in self.OBSERVATION_CUES):
            return "observation", 0.78

        if any(cue in s for cue in self.FUTURE_WORK_CUES):
            return "future_work", 0.76

        # additional scientific-style fallback signals
        if re.search(r"\b(we|our|this paper|this work)\b", s) and re.search(
            r"\b(show|demonstrate|propose|present|achieve|improve|observe|introduce)\b", s
        ):
            return "result", 0.72

        return None, 0.0

    def extract_claims_from_chunk(self, chunk: dict[str, Any]) -> list[dict]:
        sentences = self.split_sentences(chunk["text"])
        claims: list[Claim] = []

        for sent_idx, sentence in enumerate(sentences):
            if not self.is_valid_sentence(sentence):
                continue

            claim_type, confidence = self.classify_claim_type(sentence)
            if claim_type is None:
                continue

            normalized = self.normalizer.normalize(sentence)

            claim = Claim(
                claim_id=f'{chunk["chunk_id"]}_claim_{sent_idx}',
                paper_id=chunk["paper_id"],
                chunk_id=chunk["chunk_id"],
                chunk_index=chunk["chunk_index"],
                claim_text=sentence,
                normalized_claim=normalized,
                claim_type=claim_type,
                confidence=confidence,
                sentence_index=sent_idx,
                evidence_text=sentence,
                extraction_method="heuristic",
            )
            claims.append(claim)

            if len(claims) >= self.max_claims_per_chunk:
                break

        return [c.to_dict() for c in claims]

    def extract_claims(self, chunks: list[dict[str, Any]]) -> list[dict]:
        all_claims: list[dict] = []
        for chunk in chunks:
            all_claims.extend(self.extract_claims_from_chunk(chunk))
        return all_claims