"""Extract plain text from the Lean Startup book (PDF or EPUB)."""

from pathlib import Path

from bs4 import BeautifulSoup
from ebooklib import ITEM_DOCUMENT, epub
from pypdf import PdfReader

def extract_sections_from_epub(epub_path: str | Path) -> list[dict]:
    """
    Returns: [{"heading": str | None, "text": str}, ...]
    Walks HTML in reading order; headings start new sections.
    """
    book = epub.read_epub(str(epub_path))
    sections: list[dict] = []
    doc_count = 0

    for item in book.get_items_of_type(ITEM_DOCUMENT):
        doc_count += 1
        soup = BeautifulSoup(item.get_content(), "html.parser")

        # Optional noise removal (Q0: which tags to decompose?)
        for tag in soup(["nav", "script", "style"]):
            tag.decompose()

        current_heading: str | None = None
        buf: list[str] = []

        def flush():
            text = "\n".join(buf).strip()
            if text:
                sections.append({"heading": current_heading, "text": text})
            buf.clear()

        # Walk body elements in order
        body = soup.body or soup
        for el in body.descendants:
            if getattr(el, "name", None) in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                # Q1: new heading → what do you call first?
                flush()
                current_heading = el.get_text(" ", strip=True)
            elif getattr(el, "name", None) in {"p", "li", "blockquote"}:
                t = el.get_text(" ", strip=True)
                if t:
                    buf.append(t)
            elif getattr(el, "name", None) == "table":
                # Q2: for now, skip / or get_text — your choice; later markdown
                t = el.get_text(" ", strip=True)
                if t:
                    buf.append(t)

        flush()  # Q3: why flush at end of each HTML doc?

    print(f"epub documents: {doc_count}, sections: {len(sections)}")
    return sections


def sections_to_flat_text(sections: list[dict]) -> str:
    """Keep raw_text.txt working for debugging."""
    parts = []
    for s in sections:
        if s["heading"]:
            parts.append(s["heading"])
        parts.append(s["text"])
    return "\n\n".join(parts)

def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """Page-by-page PDF extract → one string."""
    reader = PdfReader(pdf_path)
    parts: list[str] = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            parts.append(text)
    print(f"pdf pages: {len(reader.pages)}")
    return "\n\n".join(parts)


def extract_text_from_epub(epub_path: str | Path) -> str:
    """Chapter/HTML EPUB extract → one string (strip tags)."""
    book = epub.read_epub(str(epub_path))
    parts: list[str] = []
    doc_count = 0
    for item in book.get_items_of_type(ITEM_DOCUMENT):
        doc_count += 1
        soup = BeautifulSoup(item.get_content(), "html.parser")
        text = soup.get_text(separator="\n", strip=True)
        if text:
            parts.append(text)
    print(f"epub documents: {doc_count}")
    return "\n\n".join(parts)


def extract_text(path: str | Path) -> str:
    """Route by file extension: .pdf or .epub."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_text_from_pdf(path)
    if suffix == ".epub":
        return extract_text_from_epub(path)
    raise ValueError(f"Unsupported format: {suffix} (use .pdf or .epub)")


def save_raw_text(text: str, out_path: str | Path = "artifacts/raw_text.txt") -> Path:
    """Persist extracted string so later steps don't re-extract every time."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    # Prefer EPUB (usually cleaner); fall back to PDF.
    epub_path = Path("data/lean_startup.epub")
    pdf_path = Path("data/lean_startup.pdf")
    source = epub_path if epub_path.exists() else pdf_path

    full_text = extract_text(source)
    saved = save_raw_text(full_text)

    print("source:", source)
    print("chars:", len(full_text))
    print("saved:", saved.resolve())
    print(full_text[:300])
