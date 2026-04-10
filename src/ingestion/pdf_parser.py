from __future__ import annotations

from pathlib import Path
from typing import Any

import fitz  # PyMuPDF


class PDFParser:
    def parse_pdf(self, pdf_path: str) -> dict[str, Any]:
        doc = fitz.open(pdf_path)

        pages = []
        full_text_parts = []

        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text")
            pages.append(
                {
                    "page_number": page_num,
                    "text": text,
                }
            )
            full_text_parts.append(text)

        return {
            "file_name": Path(pdf_path).name,
            "file_path": str(pdf_path),
            "num_pages": len(doc),
            "pages": pages,
            "full_text": "\n".join(full_text_parts),
        }

    def parse_folder(self, folder_path: str) -> list[dict[str, Any]]:
        folder = Path(folder_path)
        outputs = []

        for pdf_file in sorted(folder.glob("*.pdf")):
            outputs.append(self.parse_pdf(str(pdf_file)))

        return outputs