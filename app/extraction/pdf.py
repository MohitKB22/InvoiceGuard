"""PDF to text. Scanned (image-only) PDFs yield little text and fall through to
low confidence and human review; OCR is listed as future work in the README."""

from __future__ import annotations

import io

from pypdf import PdfReader


class PDFError(ValueError):
    pass


MAX_PAGES = 20


def pdf_to_text(data: bytes) -> str:
    if not data.startswith(b"%PDF"):
        raise PDFError("not a PDF file")
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:  # pypdf raises a zoo of exception types
        raise PDFError(f"unreadable PDF: {exc.__class__.__name__}") from exc
    if len(reader.pages) > MAX_PAGES:
        raise PDFError(f"PDF has {len(reader.pages)} pages; limit is {MAX_PAGES}")
    return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
