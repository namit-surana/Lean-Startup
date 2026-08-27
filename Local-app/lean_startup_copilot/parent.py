"""Parent-document retrieval: search children, expand parents into the prompt."""

from __future__ import annotations

import json
from pathlib import Path


def save_parents(
    parents: list[dict],
    out_dir: str | Path = "artifacts",
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "parents.json"
    path.write_text(json.dumps(parents, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_parents(artifacts_dir: str | Path = "artifacts") -> list[dict] | None:
    path = Path(artifacts_dir) / "parents.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def expand_child_ids(
    child_ids: list[int],
    meta: list[dict] | None,
    parents: list[dict] | None,
    max_parents: int = 3,
) -> list[str]:
    """
    Map retrieved child chunk ids -> unique parent section texts (order preserved).
    Falls back to child text if parent mapping is missing.
    """
    if not meta or not parents:
        return []

    by_id = {int(p["parent_id"]): p for p in parents}
    seen: set[int] = set()
    out: list[str] = []

    for cid in child_ids:
        if cid < 0 or cid >= len(meta):
            continue
        pid = meta[cid].get("parent_id")
        if pid is None:
            continue
        pid = int(pid)
        if pid in seen:
            continue
        seen.add(pid)
        parent = by_id.get(pid)
        if parent is None:
            continue
        heading = parent.get("heading")
        body = parent.get("text") or ""
        text = f"[{heading}]\n{body}" if heading else body
        out.append(text)
        if len(out) >= max_parents:
            break

    return out
