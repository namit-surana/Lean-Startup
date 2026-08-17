# Lean Startup Copilot

**Local advanced RAG system** built from scratch over *The Lean Startup* — no LangChain black box, no paid APIs.

I studied retrieval end-to-end and **implemented** each idea against a real book corpus, with scenarios, ablations, and a failure log. The goal: show I understand *why* each technique exists, not only how to call a library.

| | |
|---|---|
| **Stack** | Python · MiniLM (`sentence-transformers`) · NumPy cosine · BM25 (from scratch) · RRF · Ollama |
| **Status** | Phases **1–3 implemented** · Phase **4 studied + scoped** (next build) |
| **Eval** | 6 scenarios · dense vs sparse vs hybrid ablation · `failure_log.md` |
| **Privacy** | Book + index gitignored (copyright); code + scenarios public |

---

## Skills this repo demonstrates

| Area | Evidence in this project |
|---|---|
| **Dense retrieval** | Bi-encoder embeddings, L2-normalized cosine, brute-force top-k |
| **Sparse retrieval** | BM25 built from scratch (tokenize, DF/IDF, TF saturation, length norm) |
| **Hybrid fusion** | Reciprocal Rank Fusion (rank-based, not naive score mixing) |
| **ANN intuition** | Toy IVF lab — recall@k vs brute-force + speedup |
| **Document processing** | EPUB structure parse, recursive chunking, section metadata |
| **Parent-document (small→big)** | Embed/search children; expand parent sections into the prompt |
| **Grounded generation** | Constrained prompt + local LLM; out-of-book refusal scenario |
| **Evaluation discipline** | Scenario set, mode ablation, layer attribution (retrieval vs chunking vs gen) |
| **Production judgment** | Rejected synonym hacks; prefer durable designs (rewrite/HyDE in Phase 4) |

**Phase 4 (studied — implementation next):** query rewrite, HyDE, multi-query, cross-encoder reranking, contextual retrieval, GraphRAG, agentic RAG, adaptive routing.

---

## Architecture (what runs today)

```text
                    ┌─────────────────────────┐
  EPUB/PDF ────────►│ Extract sections        │
                    │ (heading + body)        │
                    └───────────┬─────────────┘
                                ▼
                    ┌─────────────────────────┐
                    │ Recursive chunk         │
                    │ children + parent map   │
                    └───────────┬─────────────┘
                                ▼
              ┌─────────────────┴─────────────────┐
              ▼                                   ▼
     MiniLM embeddings                      BM25 index
     (dense, children)                      (sparse, children)
              └─────────────────┬─────────────────┘
                                ▼
                         RRF hybrid fuse
                                ▼
                    heading post-filter (soft)
                                ▼
                    parent expand (top sections)
                                ▼
                      grounded prompt → Ollama
```

**Index once:** `python -m lean_startup_copilot index`  
**Ask:** `python -m lean_startup_copilot ask --scenario data/scenarios/... --retriever hybrid`

---

## Progress by phase (task-level)

### Phase 1 — Baseline RAG ✅ *Implemented*

**Problem:** Can I answer book questions locally with embeddings only?

| Task / deliverable | Status | Outcome |
|---|---|---|
| Project layout + deps | ✅ | Package CLI (`index` / `ask`) |
| PDF + EPUB extract | ✅ | Prefer EPUB; save `raw_text.txt` |
| Fixed-size chunking | ✅ | 600 chars / 100 overlap (baseline) |
| Embed + store | ✅ | MiniLM → `embeddings.npy` + `chunks.json` |
| Brute-force retrieve | ✅ | Cosine top-k |
| Prompt + Ollama | ✅ | Grounded answers |

**Lesson learned:** Dense helps paraphrases; fixed windows cut mid-sentence; exact jargon (e.g. IMVU) needs sparse.

---

### Phase 2 — Hybrid retrieval ✅ *Implemented*

**Problem:** Meaning *and* exact terms — fuse without mixing incompatible score scales.

| Task / deliverable | Status | Outcome |
|---|---|---|
| Dense vs sparse theory | ✅ | Documented tradeoffs |
| BM25 from scratch | ✅ | `bm25.py` build / save / load / search |
| RRF fusion | ✅ | `hybrid.py`; default retriever = hybrid |
| CLI ablation | ✅ | `--retriever dense\|sparse\|hybrid` |
| Scenario suite | ✅ | `01`–`06` (launch, IMVU, vanity, MVP, pivot, OOB) |
| Failure log | ✅ | Per-scenario ids + verdicts + layer |
| Toy IVF | ✅ | ~0.88 recall@5, ~7× faster on this corpus |

```powershell
python -m lean_startup_copilot.ablate --k 5
python -m lean_startup_copilot.toy_ivf --nlist 32 --nprobe 4 --k 5
```

**Lesson learned:** Hybrid beats either alone on mixed queries; chunking/structure debt remains → Phase 3.

---

### Phase 3 — Structure-aware RAG 🔄 *Mostly implemented*

**Problem:** Don’t throw away document structure; retrieve precise, expand rich context.

| # | Task | Status | What shipped |
|---|---|---|---|
| 1 | Theory (recursive, metadata, parent) | ✅ | Pre vs post filter; child vs parent roles |
| 2 | Recursive chunker | ✅ | Para → line → sentence → word |
| 3 | Re-index | ✅ | ~1321 children, dense + BM25 rebuilt |
| 4 | Semantic chunker lab | ⏸ | Deferred (embed-at-chunk cost) |
| 5 | EPUB heading/sections | ✅ | `extract_sections_from_epub` |
| 6 | Metadata schema | ✅ | `chunks_meta.json` (`heading`, `parent_id`, …) |
| 7 | Metadata filter | 🔄 | Heading **post-filter** + fallback; true pre-filter still open |
| 8 | Parent-document retrieval | ✅ | Search children → expand unique parents (`parent.py`) |
| 9 | CLI `--chunker` / `--expand` | ⏳ | Planned |
| 10 | Phase 3 failure-log refresh | ⏳ | Planned |

**Lesson learned:** Parent expand only helps if children ranked well. Meeting-style paraphrases (“tiny version… learn”) still miss MVP sections — **query–corpus mismatch**, not expandable by metadata alone. That failure drives Phase 4.

---

### Phase 4 — Advanced retrieval 📘 *Studied · implementation next*

**Problem:** Fix bad/vague queries and ranking ambiguity *before* / *after* the Phase 1–3 core — without synonym maps.

| # | Technique | Failure mode it targets | Status |
|---|---|---|---|
| 4.1 | Query rewrite / HyDE / multi-query | Vague or paraphrase queries (e.g. MVP without saying “MVP”) | 📘 Studied → build next |
| 4.2 | Cross-encoder reranking | Bi-encoder “topically close but wrong” (front matter) | 📘 Studied → build next |
| 4.3 | Contextual retrieval | Ambiguous chunks (“it grew 340%…”) | 📘 Studied → lab next |
| 4.4 | GraphRAG | Multi-hop relationship questions | 📘 Studied → optional lab |
| 4.5 | Agentic RAG | Multi-fact / compositional questions | 📘 Studied → optional lab |
| 4.6 | Adaptive RAG | Don’t run expensive paths on simple lookups | 📘 Studied → router next |

**Implementation order (planned):** rewrite → multi-query → HyDE ablation on `04_mvp` → local cross-encoder rerank → adaptive router → contextual lab → optional GraphRAG/agentic.

---

### Later (roadmap)

| Phase | Focus |
|---|---|
| 5 | Systematic evaluation & refusal quality |
| 6 | Production scale (ANN / vector DB) |

---

## Evaluation approach (recruiter-relevant)

I don’t claim “RAG works” from vibes. Each change is checked with:

1. **Fixed scenarios** in `data/scenarios/` (exact term, paraphrase, out-of-book)
2. **Ablation** across dense / sparse / hybrid (same question → different id lists)
3. **Layer attribution** in `failure_log.md` — was it retrieval, chunking, or generation?
4. **Honest gaps** — e.g. parent expand ≠ fix for wrong children; synonyms rejected as non-production

That discipline is intentional: production RAG fails in layers, and debugging requires naming the layer.

---

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Place your own book at data/lean_startup.epub (not committed)
python -m lean_startup_copilot index

python -m lean_startup_copilot ask --scenario data/scenarios/01_failed_launch.txt
python -m lean_startup_copilot ask --scenario data/scenarios/04_mvp_paraphrase.txt --retriever hybrid
```

Requires [Ollama](https://ollama.com) with `llama3.2` (or change the model in `generate.py`).

---

## Repo layout

```text
lean_startup_copilot/
  extract.py     # PDF/EPUB + section extract
  chunking.py    # fixed + recursive + section→children/parents
  embed.py       # MiniLM + save index
  retrieve.py    # dense cosine
  bm25.py        # sparse BM25 (from scratch)
  hybrid.py      # RRF
  metadata.py    # heading post-filter
  parent.py      # parent expand
  prompt.py      # grounded prompt
  generate.py    # Ollama
  pipeline.py    # index + ask orchestration
  ablate.py      # retrieval ablation
  toy_ivf.py     # ANN lab
data/scenarios/  # eval prompts
failure_log.md   # measured failures + takeaways
artifacts/       # local only (gitignored)
```

---

## Design principles

- **Implement to understand** — BM25, RRF, recursive split, parent expand written in-project
- **Measure before claiming wins** — scenarios + failure log
- **Local / zero API cost** for the core path
- **No fake “production” shortcuts** — e.g. hardcoded synonym tables for one jargon family
- **Book stays private** — code teaches the system; you bring your own copy of the book

---

## License / book notice

This repository contains **code and evaluation scenarios only**. *The Lean Startup* is copyrighted; EPUB/PDF and generated `artifacts/` are gitignored. Clone → add your book → `index` → `ask`.
