# Lean Startup Copilot

A **local, zero-cost RAG** over *The Lean Startup* — built phase by phase while studying retrieval systems.

Stack: Python · `sentence-transformers` (MiniLM) · NumPy cosine · BM25 · RRF hybrid · Ollama (`llama3.2`) · no paid APIs.

---

## Why this project

Learn production RAG ideas by implementing them on one real book:

1. Extract and chunk
2. Dense retrieval
3. Sparse + hybrid fusion
4. Structure-aware chunking and metadata
5. Parent-document expand

Each phase maps to study notes → theory check → code → scenarios → `failure_log.md`.

---

## Setup

1. Create a venv and install deps:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Install [Ollama](https://ollama.com) and pull a local model (default: `llama3.2`).
3. Put **your own** book copy at `data/lean_startup.epub` (PDF also supported).

**Not in git (by design):** book files, `artifacts/` (full extracted text + index), `.venv/`.

---

## Quick start

```powershell
# Build index (extract → chunk → BM25 → embeddings → parents)
python -m lean_startup_copilot index

# Ask a scenario (hybrid retrieve + parent expand → Ollama)
python -m lean_startup_copilot ask --scenario data/scenarios/01_failed_launch.txt
python -m lean_startup_copilot ask --scenario data/scenarios/04_mvp_paraphrase.txt --retriever hybrid
```

`--retriever`: `dense` | `sparse` | `hybrid` (default **hybrid**).

---

## Roadmap by phase

### Phase 1 — Baseline book RAG ✅

**Goal:** End-to-end local pipeline: extract → chunk → embed → brute-force cosine → prompt → Ollama.

| Area | What we built |
|---|---|
| Extract | PDF (`pypdf`) + EPUB (`ebooklib` + BeautifulSoup) → `artifacts/raw_text.txt` |
| Chunk | Fixed-size first (`600` / overlap `100`), kept for comparison |
| Embed | MiniLM → `embeddings.npy` + `chunks.json` |
| Retrieve | Brute-force cosine top-k |
| Generate | Grounded prompt + Ollama HTTP |

**Lesson:** Dense-only works for paraphrases, but fixed windows cut mid-sentence and miss exact jargon.

---

### Phase 2 — Hybrid retrieval ✅

**Goal:** Book-ready retriever — meaning **and** exact terms.

| Task theme | Status | What shipped |
|---|---|---|
| Dense vs sparse theory | ✅ | Documented in study / failure log |
| BM25 from scratch | ✅ | `bm25.py` — tokenize, index, save/load |
| Hybrid + RRF | ✅ | `hybrid.py` + `pipeline.ask` |
| CLI ablation | ✅ | `--retriever dense\|sparse\|hybrid` |
| Scenarios | ✅ | `data/scenarios/01`–`06` |
| Failure log | ✅ | Phase 2 ablation in `failure_log.md` |
| Toy IVF lab | ✅ | `toy_ivf.py` — recall vs brute-force |

**Commands:**

```powershell
python -m lean_startup_copilot.ablate --k 5
python -m lean_startup_copilot.toy_ivf --nlist 32 --nprobe 4 --k 5
```

**Lesson:** Hybrid helps; fixed chunking + no chapter structure still hurt (IMVU story, tables). → Phase 3.

---

### Phase 3 — Structure-aware book RAG 🔄

**Goal:** Keep document structure (headings/sections), metadata, and small-to-big (parent) retrieval — without throwing away Phase 2 hybrid search.

| # | Task | Status | Notes |
|---|---|---|---|
| 1 | Theory check | ✅ | Recursive vs fixed, pre vs post filter, parent/child |
| 2 | Recursive chunker | ✅ | `chunking.py` — para → line → sentence → word |
| 3 | Re-index + compare | ✅ | ~1321 children; dense + BM25 rebuilt |
| 4 | Semantic chunker (lab) | ⏸ Deferred | Extra embed cost; later |
| 5 | EPUB structure parsing | ✅ | `extract_sections_from_epub` — heading → section |
| 6 | Metadata schema | ✅ | `chunks_meta.json` (`chunk_id`, `heading`, `parent_id`, …) |
| 7 | Metadata filter | 🔄 Partial | Heading **post-filter** with fallback; real pre-filter / soft routing still open |
| 8 | Parent-document retrieval | ✅ | Search children → expand unique section parents (`parent.py`) |
| 9 | CLI `--chunker` / `--expand` | ⏳ Later | Planned |
| 10 | Phase 3 scenarios + failure log | ⏳ Later | Planned |

**Current ask path:**

```text
query
  → dense + BM25 + RRF on child chunks
  → optional heading post-filter
  → expand up to 3 parent sections
  → prompt → Ollama
```

**Known gap:** Parent expand helps context only if children ranked well. Paraphrases like MVP still often retrieve front-matter/intro chunks (retrieval layer — Task 7 unfinished).

---

### Later phases (study map, not built yet)

| Phase | Focus (planned) |
|---|---|
| 4 | Query understanding / rewrite |
| 5 | Evaluation & refusal quality |
| 6 | Scaling (ANN / vector DB) |

---

## Repo layout

```text
lean_startup_copilot/
  extract.py      # PDF / EPUB (+ section extract)
  chunking.py     # fixed + recursive + section→children
  embed.py        # MiniLM encode + save index
  retrieve.py     # cosine top-k
  bm25.py         # sparse index
  hybrid.py       # RRF fuse
  metadata.py     # heading post-filter
  parent.py       # parents.json + expand
  prompt.py       # grounded prompt
  generate.py     # Ollama
  pipeline.py     # index + ask
  ablate.py       # Phase 2 id ablation
  toy_ivf.py      # Phase 2 ANN lab
data/scenarios/   # evaluation prompts (safe to commit)
artifacts/        # generated locally (gitignored)
failure_log.md    # what failed and why
```

---

## Design rules we follow

- **Local only** — no OpenAI/Anthropic keys required for the core path
- **Book stays private** — EPUB/PDF and extracted index are gitignored
- **Learn by measuring** — scenarios + failure log before “it feels better”
- **No temporary hacks as the final answer** — e.g. synonym maps for one jargon family are rejected in favor of durable designs

---

## License / book notice

This repo is **code + scenarios only**. *The Lean Startup* is copyrighted; supply your own copy locally and run `index` yourself.
