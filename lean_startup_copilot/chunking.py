from __future__ import annotations

from pathlib import Path


def chunk_text_fixed(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    """Phase 1 fixed-size chunker (keep for comparison)."""
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def _recursive_split(
    text: str,
    max_chars: int,
    separators: list[str],
) -> list[str]:
    """Split using largest separator that still fits; recurse if a piece is too big."""
    text = text.strip()
    if not text:
        return []

    # Q1: if text already fits, what do you return?
    if len(text) <= max_chars:
        return [text]

    # Q2: what if separators list is empty? (last resort: hard cut)
    if not separators:
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]

    separator = separators[0]
    rest = separators[1:]

    # Q3: how do you split text on this separator?
    pieces = text.split(separator)

    chunks: list[str] = []
    current = ""

    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue

        # Q4: build candidate = current + separator + piece (if current exists)
        candidate = (current + separator + piece) if current else piece

        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)

            # Q5: piece alone still too big AND we have smaller separators → what call?
            if len(piece) > max_chars and rest:
                chunks.extend(_recursive_split(piece,max_chars,rest))
                current = ""
            else:
                current = piece

    if current:
        chunks.append(current)
    return chunks


def _apply_overlap(chunks: list[str], overlap: int) -> list[str]:
    """Copy last `overlap` chars of chunk i into the start of chunk i+1."""
    if overlap <= 0 or len(chunks) <= 1:
        return chunks

    out = [chunks[0]]
    for i in range(1, len(chunks)):
        prev = out[-1]
        # Q6: what prefix from prev do you prepend to chunks[i]?
        prefix = prev[-overlap:]
        merged = prefix + chunks[i]
        out.append(merged)
    return out


def recursive_chunk(
    text: str,
    max_chars: int = 600,
    overlap: int = 100,
    separators: list[str] | None = None,
) -> list[dict]:
    if separators is None:
        # Q7: write the default separator list (para → line → sentence → word)
        separators = ["\n\n", "\n", ". ", " "]

    raw = _recursive_split(text, max_chars, separators)
    raw = _apply_overlap(raw, overlap)

    records = []
    for i, chunk in enumerate(raw):
        records.append(
            {
                "text": chunk,
                "chunk_id": i,
                "heading": None,       # Task 6 fills this later
                "char_start": None,    # optional later
            }
        )
    return records


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    """Pipeline-compatible: recursive by default, returns plain strings."""
    # Q8: how do you get list[str] from recursive_chunk(...)?
    records = recursive_chunk(text, max_chars=chunk_size, overlap=overlap)
    return [r["text"] for r in records]
def chunk_sections(
    sections: list[dict],
    max_chars: int = 600,
    overlap: int = 100,
) -> tuple[list[dict], list[dict]]:
    """
    Each section: {"heading": str|None, "text": str}

    Returns:
      children — chunk records (embedded/searched)
      parents  — one record per section (expanded into the prompt)
    """
    all_records: list[dict] = []
    parents: list[dict] = []
    chunk_id = 0
    parent_id = 0

    for section in sections:
        heading = section.get("heading")
        body = section.get("text") or ""
        if not body.strip():
            continue

        parents.append(
            {
                "parent_id": parent_id,
                "heading": heading,
                "text": body,
            }
        )

        # Q1: chunk only the body (not the whole book). Which function?
        parts = recursive_chunk(body, max_chars=max_chars, overlap=overlap)

        for part in parts:
            all_records.append(
                {
                    "text": part["text"],
                    "chunk_id": chunk_id,
                    "parent_id": parent_id,
                    "heading": heading,  # Q2: use section heading
                    "char_start": part.get("char_start"),
                }
            )
            chunk_id += 1

        parent_id += 1

    return all_records, parents

if __name__ == "__main__":
    text = Path("artifacts/raw_text.txt").read_text(encoding="utf-8")

    fixed = chunk_text_fixed(text)
    rec = recursive_chunk(text)

    print("fixed num:", len(fixed))
    print("recursive num:", len(rec))
    print("first recursive chars:", len(rec[0]["text"]))
    print(rec[0]["text"][:300])
    print("keys:", rec[0].keys())