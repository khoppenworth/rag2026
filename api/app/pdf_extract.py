import fitz  # PyMuPDF


def extract_pages(pdf_path: str) -> list[tuple[int, str]]:
    """Return list of (page_number_1based, text)"""
    out = []
    with fitz.open(pdf_path) as doc:
        for i in range(doc.page_count):
            page = doc.load_page(i)
            txt = page.get_text("text") or ""
            out.append((i + 1, txt))
    return out
