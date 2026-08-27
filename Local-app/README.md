# Lean Startup Copilot

**Local advanced RAG system** built from scratch over *The Lean Startup* — no LangChain black box, no paid APIs.

I studied retrieval end-to-end and **implemented** each idea against a real book corpus, with scenarios, ablations, and a failure log. The goal: show I understand *why* each technique exists, not only how to call a library.

**How I learned (theory → questions → code → measure):** see [`STUDY_JOURNAL.md`](STUDY_JOURNAL.md).

| | |
|---|---|
| **Stack** | Python · MiniLM · NumPy cosine · BM25 (from scratch) · RRF · CrossEncoder · Ollama |
| **Status** | Phases **1–3** done · Phase **4 in progress** (multi-query + rerank shipped) |
| **Eval** | 6 scenarios · dense/sparse/hybrid ablation · cosine-margin debug · `failure_log.md` |
| **Privacy** | Book + index gitignored (copyright); code + scenarios public |

---

## Skills this repo demonstrates

| Area | Evidence in this project |
|---|---|
| **Dense retrieval** | Bi-encoder embeddings, L2-normalized cosine, brute-force top-k |
| **Sparse retrieval** | BM25 built from scratch (tokenize, DF/IDF, TF saturation, length norm) |
| **Hybrid fusion** | Reciprocal Rank Fusion (rank-based, not naive score mixing) |
| **Multi-query retrieval** | Ollama rewrites → retrieve each → RRF fuse (`multi_query.py`) |
| **Cross-encoder reranking** | Local `ms-marco-MiniLM` CE on top-N shortlist (`rerank.py`) |
| **Ranking diagnostics** | Print dense cosine + #1–#2 margin → decide when CE may help |
| **ANN intuition** | Toy IVF lab — recall@k vs brute-force + speedup |
| **Document processing** | EPUB structure parse, recursive chunking, section metadata |
| **Parent-document (small→big)** | Embed/search children; expand parent sections into the prompt |
| **Grounded generation** | Constrained prompt + local LLM; out-of-book refusal scenario |
| **Evaluation discipline** | Scenario set, mode ablation, layer attribution (retrieval vs chunking vs gen) |
| **Production judgment** | Rejected synonym hacks; measured when rerank helps vs hurts |

**Phase 4 still open:** single-query rewrite, HyDE, contextual retrieval lab, GraphRAG, agentic RAG, adaptive router.

---

## Architecture (what runs today)

```text
  EPUB/PDF → section extract → recursive children + parent map
                    │
        ┌───────────┴───────────┐
        ▼                       ▼
   MiniLM (dense)            BM25 (sparse)
        └───────────┬───────────┘
                    ▼
    optional --multi-query (Ollama rewrites → retrieve each → RRF)
                    ▼
              RRF hybrid shortlist (N)
                    ▼
         cosine scores + margin (debug)
                    ▼
         optional --rerank (cross-encoder → top k)
                    ▼
         heading post-filter (soft) → parent expand → Ollama
```

**Default path** stays cheap: hybrid + parent expand.  
**Phase 4 flags** turn on expensive stages for learning / hard paraphrases.

---

## Progress by phase (task-level)

### Phase 1 — Baseline RAG ✅

| Task / deliverable | Status | Outcome |
|---|---|---|
| Project layout + deps | ✅ | Package CLI (`index` / `ask`) |
| PDF + EPUB extract | ✅ | Prefer EPUB; save `raw_text.txt` |
| Fixed-size chunking | ✅ | 600 / 100 baseline |
| Embed + store | ✅ | MiniLM → `embeddings.npy` + `chunks.json` |
| Brute-force retrieve | ✅ | Cosine top-k |
| Prompt + Ollama | ✅ | Grounded answers |

**Lesson:** Dense helps paraphrases; fixed windows cut mid-sentence; exact jargon needs sparse.

---

### Phase 2 — Hybrid retrieval ✅

| Task / deliverable | Status | Outcome |
|---|---|---|
| BM25 from scratch | ✅ | `bm25.py` |
| RRF fusion | ✅ | Default `--retriever hybrid` |
| Scenarios + failure log | ✅ | `01`–`06` + ablation table |
| Toy IVF | ✅ | ~0.88 recall@5, ~7× faster |

```powershell
python -m lean_startup_copilot.ablate --k 5
python -m lean_startup_copilot.toy_ivf --nlist 32 --nprobe 4 --k 5
```

---

### Phase 3 — Structure-aware RAG 🔄

| # | Task | Status | Notes |
|---|---|---|---|
| 1–3 | Theory, recursive chunker, re-index | ✅ | ~1321 children |
| 4 | Semantic chunker lab | ⏸ | Deferred |
| 5–6 | EPUB sections + metadata | ✅ | `heading`, `parent_id` |
| 7 | Metadata filter | 🔄 | Post-filter only |
| 8 | Parent-document retrieval | ✅ | `parent.py` |
| 9–10 | CLI chunker/expand + Phase 3 log | ⏳ | Parked |

**Lesson:** Parent expand cannot fix a bad child shortlist. Query–corpus mismatch → Phase 4.

---

### Phase 4 — Advanced retrieval 🔄 *In progress*

| # | Technique | Status | What shipped / learned |
|---|---|---|---|
| 1 | Theory check | ✅ | HyDE vs multi vs CE vs adaptive |
| 2 | Single-query rewrite | ⏳ | Not separate yet (multi covers rewrite family) |
| 3 | **Multi-query** | ✅ | `--multi-query` / `--multi-n` · Ollama variants · RRF merge |
| 4 | HyDE | ⏳ | Next lab |
| 5 | **Cross-encoder rerank** | ✅ | `--rerank` / `--rerank-n` · local CE |
| — | Cosine margin debug | ✅ | Print cos + gap; hint when CE may help |
| 6 | Contextual retrieval | ⏳ | Lab |
| 7 | Adaptive router | ⏳ | Gate CE / multi by query type + margin |
| 8–9 | GraphRAG / agentic labs | ⏳ | Optional |
| 10 | Phase 4 failure log | ⏳ | Document ablations |

#### Measured lessons (important)

| Setup | `04_mvp_paraphrase` | `01_failed_launch` |
|---|---|---|
| Hybrid + CE only | Weak MVP grounding | CE demoted **Pivot** (`690`) → wrong concept |
| **Multi-query + CE** | Strong: rewrites said “MVP”; shortlist hit MVP sections; good cite | Depends on rewrite quality; CE can still drop Pivot |
| Cosine margin | Close margin ⇒ CE *may* help | Close margin but CE still hurt — **measure, don’t always rerank** |

**Production judgment:** multi-query improves the **candidate pool**; CE only reorders what’s inside. Bad rewrites or blind `--rerank` can regress. Adaptive routing is the next fix.

---

### Later

| Phase | Focus |
|---|---|
| 5 | Systematic eval & refusal quality |
| 6 | ANN / vector DB at scale |

---

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Place your own book at data/lean_startup.epub (not committed)
python -m lean_startup_copilot index

# Default hybrid + parent expand
python -m lean_startup_copilot ask --scenario data/scenarios/01_failed_launch.txt --retriever hybrid

# Phase 4: multi-query + optional cross-encoder
python -m lean_startup_copilot ask --scenario data/scenarios/04_mvp_paraphrase.txt --retriever hybrid --multi-query
python -m lean_startup_copilot ask --scenario data/scenarios/04_mvp_paraphrase.txt --retriever hybrid --multi-query --rerank
```

| Flag | Meaning |
|---|---|
| `--retriever dense\|sparse\|hybrid` | Stage-1 channel (default hybrid) |
| `--multi-query` | LLM rewrites → retrieve each → RRF fuse |
| `--multi-n N` | Number of rewrites (default 3; original always kept) |
| `--rerank` | Cross-encoder on shortlist → top `k` |
| `--rerank-n N` | Shortlist size before CE (default 20) |

Requires [Ollama](https://ollama.com) with `llama3.2`.

---

## Evaluation approach

1. Fixed scenarios in `data/scenarios/`
2. Ablate dense / sparse / hybrid / multi-query / rerank
3. Layer attribution in `failure_log.md`
4. Cosine margin printed every `ask` — empirical gate for CE
5. Honest gaps documented (rerank not always a win; rewrite prompt quality matters on small local LLMs)

---

## Repo layout

```text
lean_startup_copilot/
  extract.py      # PDF/EPUB + section extract
  chunking.py     # fixed + recursive + section→children/parents
  embed.py        # MiniLM + save index
  retrieve.py     # dense cosine + margin debug
  bm25.py         # sparse BM25 (from scratch)
  hybrid.py       # RRF
  multi_query.py  # Phase 4: rewrite variants + fuse
  rerank.py       # Phase 4: cross-encoder
  metadata.py     # heading post-filter
  parent.py       # parent expand
  prompt.py / generate.py
  pipeline.py     # index + ask
  ablate.py / toy_ivf.py
data/scenarios/
failure_log.md
artifacts/        # gitignored
```

---

## Design principles

- **Implement to understand** — BM25, RRF, multi-query, CE wired in-project
- **Measure before claiming wins** — scenarios + cosine margins + failure log
- **Local / zero API cost** for the core path
- **No synonym-map shortcuts** as the “production” answer
- **Flags over defaults** for expensive Phase 4 stages until adaptive routing exists
- **Book stays private** — bring your own copy; index locally

---

## License / book notice

This repository contains **code and evaluation scenarios only**. *The Lean Startup* is copyrighted; EPUB/PDF and generated `artifacts/` are gitignored. Clone → add your book → `index` → `ask`.
