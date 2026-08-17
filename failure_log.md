# Failure Log — Lean Startup Copilot

## Phase 1 (dense-only baseline)

| Scenario | Verdict | Layer | Notes |
|---|---|---|---|
| 01 failed launch (early dense) | Partial | retrieval / chunking | Brute-force dense returned launch-adjacent chunks; fixed-size chunks cut mid-sentence. |

---

## Phase 2 goal check

Hybrid (dense + BM25 + RRF) is the default. Ablation via `--retriever dense|sparse|hybrid`.

### Retrieval ablation (top-5 ids)

| Scenario | Dense ids | Sparse ids | Hybrid ids |
|---|---|---|---|
| 01_failed_launch | 45, 546, 5, 59, 969 | 381, 737, 173, 399, 757 | 381, 546, 595, 45, 737 |
| 02_imvu_exact | 1003, 745, 180, 1004, 566 | 0, 28, 2, 768, 8 | 1003, 0, 745, 28, 180 |
| 03_vanity_metrics | 571, 276, 39, 382, 312 | 164, 948, 160, 249, 429 | 571, 948, 425, 375, 164 |
| 04_mvp_paraphrase | 45, 5, 60, 44, 601 | 24, 757, 158, 141, 758 | 669, 45, 24, 5, 757 |
| 05_pivot_paraphrase | 496, 45, 119, 44, 68 | 496, 594, 512, 578, 70 | 496, 594, 119, 45, 512 |
| 06_out_of_book | 104, 971, 420, 231, 91 | 93, 92, 316, 342, 156 | 92, 971, 91, 104, 93 |

### Generation + layer verdicts

| Scenario | Mode | Concept returned | Verdict | Layer | Notes |
|---|---|---|---|---|---|
| 01_failed_launch | hybrid | Pivot | Pass | — | Good fit for stalled growth / rebuild debate. Sparse still surfaces table chunk 737 (“months ago”); RRF keeps it but does not let it dominate. |
| 02_imvu_exact | dense | Overarchitecture / early trap | Partial | retrieval | Mentions IMVU but weak on “what went wrong early” product story. |
| 02_imvu_exact | sparse | Pivot (weak) | Fail | retrieval | Query has many common tokens (`lean`, `startup`, `email`…). Front-matter chunk 0 ranks high; IMVU signal diluted. Classic sparse noise on long queries. |
| 02_imvu_exact | hybrid | Overarchitecture | Partial | retrieval / chunking | Mixes dense IMVU hits + sparse; still not the best early-IMVU narrative chunks. Exact-term win is incomplete until better chunking/metadata (Phase 3). |
| 03_vanity_metrics | hybrid | Measure (not “vanity metrics” name) | Partial | retrieval / generation | Right neighborhood (metrics/projections); model under-named the jargon. Sparse helped pull metric-y chunks into fusion. |
| 04_mvp_paraphrase | dense | MVP | Pass | — | Paraphrase without saying “MVP” — dense wins as designed. |
| 04_mvp_paraphrase | sparse | MVP | Pass | — | Still found MVP via related terms in book. |
| 04_mvp_paraphrase | hybrid | MVP | Pass | — | Best of both; clear PRD-ready answer. |
| 05_pivot_paraphrase | hybrid | Pivot | Pass | — | Dense+sparse both liked 496; RRF reinforced agreement. |
| 06_out_of_book | hybrid | (refusal) | Pass | generation | Correctly said not enough info (SnapTax context ≠ Delaware C-Corp deadline). Retrieval still returned “least bad” tax-adjacent chunks — expected. |

### Ablation takeaways

1. **Paraphrase / meaning** (04 MVP, 05 pivot): dense or hybrid strong; sparse alone is luckier than theory predicts when the book repeats the jargon nearby.
2. **Long keyword queries** (02 IMVU email): sparse can rank **irrelevant high-TF common terms**; hybrid/dense needed.
3. **Out-of-corpus** (06): retrieval always returns something; **prompt “don’t know”** catches generation. Still need Phase 5 eval for systematic refusal quality.
4. **Chunking debt**: fixed 600-char windows cause mid-word cuts and weak IMVU story packing → Phase 3.

---

## Task 12 — Toy IVF lab

Command:

```powershell
python -m lean_startup_copilot.toy_ivf --nlist 32 --nprobe 4 --k 5
```

Results on 1018 MiniLM vectors:

| Metric | Value |
|---|---|
| Mean recall@5 vs brute-force | **0.88** |
| Mean brute-force query time | ~1.6 ms |
| Mean IVF query time | ~0.22 ms (~7× faster) |
| Build time (k-means nlist=32) | ~2.9 s |

Notes:
- Some queries hit recall 1.0; harder ones ~0.6–0.8 (boundary/cluster miss — the IVF risk from Phase 2 notes).
- At ~1k chunks brute-force is already fine; IVF is the **learning lab** before a real vector DB (Phase 2.4 / later).

---

## How to reproduce

```powershell
# retrieval-only ablation
python -m lean_startup_copilot.ablate --k 5

# full ask ablation
python -m lean_startup_copilot ask --scenario data/scenarios/02_imvu_exact.txt --retriever dense
python -m lean_startup_copilot ask --scenario data/scenarios/02_imvu_exact.txt --retriever sparse
python -m lean_startup_copilot ask --scenario data/scenarios/02_imvu_exact.txt --retriever hybrid

# toy IVF
python -m lean_startup_copilot.toy_ivf
```

Scenarios live in `data/scenarios/01_*.txt` … `06_out_of_book.txt`.
