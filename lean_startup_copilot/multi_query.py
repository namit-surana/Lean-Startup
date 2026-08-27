

from __future__ import annotations

import re

from lean_startup_copilot.generate import generate_answer
from lean_startup_copilot.hybrid import rrf_fuse

REWRITE_PROMPT = """You write search queries for a RAG index of Eric Ries's book The Lean Startup.

Goal: turn a messy meeting/email-style question into {n} short search queries that will match
the book's own wording (section titles and jargon), not generic startup chatter.

Rules:
- Return exactly {n} lines. Nothing else: no numbering, bullets, titles, or explanations.
- Each line is one search query (about 5–15 words).
- At least one line MUST use the most likely Lean Startup term if the situation matches, e.g.:
  rebuild / start over / change direction → pivot, persevere, pivot or persevere meeting
  tiny version / smallest thing to learn / trial before rollout → minimum viable product, MVP
  good-looking metrics that mislead → vanity metrics, actionable metrics, innovation accounting
  batch size / handoffs / inventory of work → small batches, continuous deployment
  IMVU / early product story → IMVU, early adopters, validated learning
- Other lines should cover different angles: definition, when to decide, what to measure, customer learning.
- Do NOT write vague queries like "what is the lean startup methodology" or "lean startup approach".
- Prefer book phrases over synonyms the book rarely uses.

User question:
{question}
"""


def parse_rewrites(raw: str, n: int) -> list[str]:
    """
    Turn LLM text into a clean list of query strings.
    M1: keep non-empty lines; strip bullets/numbers like "1." or "-"
    """
    lines = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        # M2: remove leading "1." "2)" "-" "*" etc.
        line = re.sub(r"^\s*(\d+[.)]\s*|[-*•]\s*)", "", line).strip()
        if line:
            lines.append(line)
    # M3: return at most n lines
    return lines[:n]


def generate_query_variants(
    question: str,
    n: int = 3,
    model: str = "llama3.2",
) -> list[str]:
    """
    Always include the original question, plus up to n LLM rewrites.
    """
    prompt = REWRITE_PROMPT.format(n=n, question=question)
    # M4: call the same Ollama helper you use for answers
    raw = generate_answer(prompt, model=model)
    rewrites = parse_rewrites(raw, n=n)
    print(f"multi-query: {len(rewrites)} rewrites from LLM")
    for i, q in enumerate(rewrites, start=1):
        print(f"  rewrite {i}: {q}")

    # M5: variants = original + rewrites (dedupe, preserve order)
    variants: list[str] = []
    seen: set[str] = set()
    for q in [question] + rewrites:
        key = q.lower().strip()
        if key and key not in seen:
            seen.add(key)
            variants.append(q)
    return variants


def fuse_multi_lists(
    ranked_lists: list[list[int]],
    top_k: int,
) -> list[int]:
    """
    M6: merge many ranked id lists the same way dense+sparse are merged.
    Hint: you already have rrf_fuse(*lists, top_k=...)
    """
    if not ranked_lists:
        return []
    return rrf_fuse(*ranked_lists, top_k=top_k)
