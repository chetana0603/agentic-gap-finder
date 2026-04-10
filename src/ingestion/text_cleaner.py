from __future__ import annotations

import re


class TextCleaner:
    @staticmethod
    def clean(text: str) -> str:
        text = text.replace("\x00", " ")

        # join hyphenated line breaks
        text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)

        # normalize line breaks
        text = re.sub(r"\r\n?", "\n", text)

        # collapse multiple newlines to paragraph boundaries
        text = re.sub(r"\n{3,}", "\n\n", text)

        # collapse excessive spaces
        text = re.sub(r"[ \t]+", " ", text)

        # trim spaces around newlines
        text = re.sub(r" *\n *", "\n", text)

        return text.strip()

    @staticmethod
    def strip_references(text: str) -> str:
        """
        Optional helper. Not used by default yet.
        """
        patterns = [
            r"\nreferences\n",
            r"\nbibliography\n",
        ]

        lowered = text.lower()
        cut_positions = []

        for pat in patterns:
            match = re.search(pat, lowered)
            if match:
                cut_positions.append(match.start())

        if cut_positions:
            return text[: min(cut_positions)].strip()

        return text