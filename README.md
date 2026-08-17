# Lean Startup Copilot

Local book RAG over *The Lean Startup* (Phase 1–3 in progress): extract → recursive chunk + section metadata → dense + BM25 → hybrid RRF → optional parent expand → Ollama.

## Setup

1. Python venv + `pip install -r requirements.txt`
2. Ollama with `llama3.2`
3. Place your own copy of the book at `data/lean_startup.epub` (or PDF).  
   **Book files and `artifacts/` are gitignored** (copyright + generated index).

## Index (once)

```powershell
python -m lean_startup_copilot index
```

Writes `artifacts/` (chunks, embeddings, BM25, parents, metadata).

## Ask

```powershell
python -m lean_startup_copilot ask --scenario data/scenarios/01_failed_launch.txt
python -m lean_startup_copilot ask --scenario data/scenarios/02_imvu_exact.txt --retriever hybrid
python -m lean_startup_copilot ask --scenario data/scenarios/04_mvp_paraphrase.txt --retriever dense
python -m lean_startup_copilot ask --scenario data/scenarios/02_imvu_exact.txt --retriever sparse
```

`--retriever` = `dense` | `sparse` | `hybrid` (default **hybrid**).  
Ask expands parent sections into the prompt by default (Task 8).

## Phase 2 extras

```powershell
# compare retrieval ids across modes
python -m lean_startup_copilot.ablate --k 5

# toy IVF vs brute-force recall/speed
python -m lean_startup_copilot.toy_ivf --nlist 32 --nprobe 4 --k 5
```

See `failure_log.md` for ablation results.
