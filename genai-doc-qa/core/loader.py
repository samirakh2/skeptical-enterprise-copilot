import re
from typing import List, Dict, Any, Tuple
from pypdf import PdfReader


# ----------------------------
# Helpers: PDF -> text
# ----------------------------

def load_pdf_pages(pdf_path: str) -> List[Dict[str, Any]]:
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        # light cleanup
        text = re.sub(r"[ \t]+", " ", text).strip()
        if text:
            pages.append({"page": i + 1, "text": text})
    return pages
