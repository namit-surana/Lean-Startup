# How I Studied Advanced RAG — Theory → Questions → Code

This document is my **learning record** for building [Lean Startup Copilot](https://github.com/namit-surana/Lean-Startup): a local RAG system over *The Lean Startup*.

I did not only read notes or only write code. For each topic I used the same loop:

```text
1. Study the concept (what / why / cost / failure mode)
2. Answer theory questions in my own words (no peeking at solutions first)
3. Get graded — fix misunderstandings
4. Fill-in-the-blank skeletons (??? ) then wire the real pipeline
5. Run scenarios, read ids/scores/answers, write what failed and which layer broke
```

That loop is intentional: interview-ready understanding comes from **explaining**, then **implementing**, then **measuring**.

Companion overview: [`README.md`](README.md) · Failure evidence: [`failure_log.md`](failure_log.md)

---

## Learning method

- **Study guide** — read phase notes (dense/sparse, RRF, parent-doc, HyDE, CE, …)
- **Theory check** — answer Q1…Qn in my own words before coding
- **Design blanks** — decide order (e.g. rerank before parent expand)
- **Code with `???`** — fill skeletons myself, then wire the pipeline
- **CLI flags** — ablate modes without editing code
- **Scenarios** — same questions in `data/scenarios/01`–`06`
- **Debug prints** — ids, headings, cosine, CE scores, margins
- **Failure log** — name the broken layer (retrieval / chunking / generation)

**Rule:** no temporary hacks as the final answer (e.g. synonym maps for one jargon family). Prefer durable techniques from the study path.

---

## Phase 1 — Baseline book RAG ✅

**Goal:** End-to-end local pipeline with no paid APIs.

### Theory I studied
- Why chunk (embedding limits, semantic dilution)
- Fixed-size vs smarter splits
- Bi-encoder + cosine similarity
- Grounded prompting + local LLM (Ollama)

### Questions I practiced
- Chunk size (chars) vs embedding dimension?
- Why L2-normalize for cosine?
- Why `chunks[i]` must align with `embeddings[i]`?

### Tasks
1. **Project setup** — venv, `requirements.txt`, package layout, CLI skeleton ✅  
2. **Theory check** — chunking / embeddings / why RAG ✅  
3. **PDF extract** — `pypdf` page loop ✅  
4. **EPUB extract** — `ebooklib` + BeautifulSoup; save `artifacts/raw_text.txt` ✅  
5. **Fixed-size chunking** — 600 chars / 100 overlap (baseline, kept for compare) ✅  
6. **Embed + store** — MiniLM → `embeddings.npy` + `chunks.json` ✅  
7. **Brute-force retrieve** — cosine top-k ✅  
8. **Prompt + Ollama generate** — grounded answers ✅  
9. **CLI** — `python -m lean_startup_copilot index|ask` ✅  

### Lesson
Dense helps paraphrase; fixed windows cut mid-sentence; exact jargon needs sparse → Phase 2.

---

## Phase 2 — Hybrid retrieval ✅

**Goal:** Meaning **and** exact terms; fuse without mixing score scales.

### Theory I studied
- Dense vs sparse (geometry vs term statistics)
- TF / IDF / BM25 length normalization
- Why you cannot add BM25 scores to cosine raw
- RRF — fuse by rank
- IVF / ANN intuition (toy lab)

### Questions I practiced
- When does sparse beat dense?
- What is `df(term)` and why rare terms matter?
- Why RRF uses ranks, not raw scores?

### Tasks
1. **Theory check** — dense vs sparse, BM25, RRF ✅  
2. **Sparse index design** — what stats to precompute at index time ✅  
3. **BM25 tokenize** — lowercase, tokens, stopwords ✅  
4. **`bm25.py`** — fill-in skeleton → build / save / load / search ✅  
5. **Wire BM25 into `index`** — `artifacts/bm25.json` ✅  
6. **`hybrid.py` RRF** — fuse dense + sparse id lists ✅  
7. **CLI `--retriever dense|sparse|hybrid`** — ablation without code edits ✅  
8. **Default hybrid in `ask`** ✅  
9. **Scenario suite `01`–`06`** — launch, IMVU, vanity, MVP, pivot, out-of-book ✅  
10. **Ablation run** — ids + generated concepts across modes ✅  
11. **Phase 2 `failure_log.md`** — layer attribution ✅  
12. **Toy IVF lab** — recall vs brute-force (~0.88 recall@5, ~7× faster) ✅  

```powershell
python -m lean_startup_copilot.ablate --k 5
python -m lean_startup_copilot.toy_ivf --nlist 32 --nprobe 4 --k 5
```

### Lesson
Hybrid wins on mixed queries; chunking/structure debt remains → Phase 3.

---

## Phase 3 — Structure-aware book RAG 🔄

**Goal:** Keep document structure; retrieve precise children; expand rich parents.

### Theory I studied
- Recursive vs fixed vs semantic chunking
- EPUB headings / tables as structure
- Metadata pre-filter vs post-filter
- Parent-document retrieval (search small, expand big)

### Questions I practiced
- Separator order for recursive split?
- Pre vs post filter — which can wipe results with small `k`?
- Embed/search child vs what goes to the LLM (parent)?
- Why hard-filtering paraphrases with heading tokens alone is dangerous?

### Tasks
1. **Theory check** — recursive, semantic cost, metadata, parent/child ✅  
2. **Recursive chunker** — `chunking.py` para → line → sentence → word ✅  
3. **Re-index + compare** — sections → recursive → dense + BM25 (~1321 children) ✅  
4. **Semantic chunker lab** — deferred (embed-at-chunk cost) ⏸  
5. **EPUB structure parsing** — `extract_sections_from_epub` (heading + body) ✅  
6. **Metadata schema** — `chunks_meta.json` (`chunk_id`, `heading`, `parent_id`, …) ✅  
7. **Metadata filter** — heading token match; wired as **post-filter** with fallback 🔄  
   - Learned: synonyms / hard heading gates are not production for free-text paraphrases  
8. **Parent-document retrieval** — search children → dedupe parents → prompt (`parent.py`) ✅  
9. **CLI `--chunker` / `--expand`** — parked ⏳  
10. **Phase 3 scenarios + failure log refresh** — parked ⏳  

### Lesson
Parent expand cannot fix a bad child shortlist. MVP paraphrase missed MVP sections (query language ≠ book language) → Phase 4.

---

## Phase 4 — Advanced retrieval 🔄

**Goal:** Fix query–corpus mismatch and ranking ambiguity. Implement to learn; keep expensive stages behind flags.

### Theory I studied
- **Query rewrite** — clean/expand before search  
- **HyDE** — embed a hypothetical answer (can be wrong; discarded after retrieve)  
- **Multi-query** — N rewrites → retrieve each → RRF/union for coverage  
- **Cross-encoder rerank** — joint `(query, chunk)` on top-N only  
- **Contextual retrieval** — index-time context prefix for embeddings  
- **GraphRAG** — multi-hop via entity/relation graph  
- **Agentic RAG** — retrieve → judge sufficiency → maybe retrieve again  
- **Adaptive RAG** — route cheap vs expensive paths by query type  

### Questions I practiced (Task 1)
- Why can HyDE’s fake answer be wrong and still help? What is discarded vs kept?
- Multi-query vs HyDE — coverage across facets vs answer-shaped embedding space?
- Why not run the cross-encoder on the whole book?
- When does rerank add little value?
- Contextual retrieval: what is embedded vs what can be shown to the LLM? When is the cost paid?
- What multi-hop failure does GraphRAG fix that hybrid + rerank still don’t?
- Agentic vs multi-query — what’s the real behavioral difference?
- What problem does Adaptive RAG solve if you could always run the heaviest path?
- For `04_mvp_paraphrase`, which tool first and why?

### Tasks
1. **Theory check** — graded Q&A above ✅  
2. **Single-query rewrite module** — not separate yet (partly covered by multi-query prompt) ⏳  
3. **Multi-query retrieval** — filled `???` in `multi_query.py`; wired `--multi-query` / `--multi-n` ✅  
   - Flow: Ollama rewrites (+ original) → retrieve each → RRF fuse → shortlist  
   - Insight: rewrite *quality* dominates; vague lines pollute the pool  
4. **HyDE** — hypothetical answer embed lab ⏳  
5. **Cross-encoder reranking** — filled `???` in `rerank.py`; wired `--rerank` / `--rerank-n` ✅  
   - Design I locked: rerank **before** parent expand; retrieve **N=20** then CE to **k=5**  
   - Final 5 with `--rerank` = CE order; without flag = RRF order (not “sort by cosine”)  
6. **Cosine margin debug** — print dense cosine + #1–#2 gap; hint when CE may help ✅  
7. **Contextual retrieval lab** ⏳  
8. **Adaptive router** — gate multi / CE / direct by query type + margin ⏳  
9. **GraphRAG tiny lab** ⏳  
10. **Agentic tiny lab** ⏳  
11. **Phase 4 failure log / docs** — README + this journal; formal ablation table still open ⏳  

### What I measured while studying Tasks 3 + 5

On **`04_mvp_paraphrase`**: multi-query rewrites that named MVP pulled real MVP sections into the shortlist; with CE, cites became book-grounded — a clear win vs hybrid-only.

On **`01_failed_launch`**: original retrieve often had **Pivot** (`690`) on top; blind CE demoted it toward accounting/batches and hurt the answer. Close cosine margin means “CE *might* help,” not “always turn CE on.” Rewrites must say pivot/persevere — a longer prompt alone did not make the small local model obey.

**Judgment I can defend:** multi-query grows the candidate pool; CE only reorders it; adaptive gating comes next.

---

## Concepts ↔ code

- Extract / sections → `extract.py`  
- Recursive chunk + parents → `chunking.py`, `parent.py`  
- Dense retrieve + margin → `embed.py`, `retrieve.py`  
- BM25 → `bm25.py`  
- RRF → `hybrid.py`  
- Multi-query → `multi_query.py`  
- Cross-encoder → `rerank.py`  
- Metadata post-filter → `metadata.py`  
- Orchestration → `pipeline.py`, `__main__.py`  
- Eval → `data/scenarios/`, `failure_log.md`, `ablate.py`, `toy_ivf.py`  

---

## How to reproduce study runs

```powershell
python -m lean_startup_copilot ask --scenario data/scenarios/04_mvp_paraphrase.txt --retriever hybrid
python -m lean_startup_copilot ask --scenario data/scenarios/04_mvp_paraphrase.txt --retriever hybrid --multi-query
python -m lean_startup_copilot ask --scenario data/scenarios/04_mvp_paraphrase.txt --retriever hybrid --multi-query --rerank
python -m lean_startup_copilot ask --scenario data/scenarios/01_failed_launch.txt --retriever hybrid --multi-query --rerank
```

- `--retriever dense|sparse|hybrid` — stage-1 channel  
- `--multi-query` / `--multi-n` — LLM rewrites + fuse  
- `--rerank` / `--rerank-n` — cross-encoder on shortlist  

---

## Why this document exists

I can **explain** each RAG idea, **implement** the pieces (often by filling `???` myself), and **measure** failures by layer when evidence disagrees with theory.

Repo: https://github.com/namit-surana/Lean-Startup
