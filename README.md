# RAG-Agent

A progressive Retrieval-Augmented Generation (RAG) project progressing from a minimal in-memory NumPy prototype to a multi-PDF **Hybrid Search + CrossEncoder + LangGraph Corrective RAG Agent**, evaluated with **RAGAs**.

## Agent Architecture

```mermaid
flowchart LR
    S((Start)) --> C[condense]
    C --> P[plan]
    P -->|chitchat| CH[chitchat]
    P -->|single / comparison| R[retrieve]
    R --> G[grade]
    G -->|confident| GEN[generate]
    G -->|partial weak & out of retries| GEN
    G -->|weak & retries left| RW[rewrite]
    RW --> R
    G -->|weak & out of retries| AB[abstain]
    CH --> E((End))
    GEN --> E
    AB --> E
```

### Example `q15` Agent Trace (Multi-Document Comparison Decomposition)

```text
[condense] No history; question used as-is.
[plan]     intent=comparison; 2 sub-queries
[retrieve] 'Transformer weight matrices LoRA adapts by default'
        -> 4 chunks; top 3.998 (LoRA- Low-Rank Adaptation of Large Language Models.pdf, p.5)
[retrieve] 'QLoRA necessary weight matrices to match 16-bit full fine-tuning'
        -> 4 chunks; top 5.880 (QLoRA- Efficient Finetuning of Quantized LLMs.pdf, p.7)
[grade]    threshold=-2.0; best scores={'Transformer weight matrices LoRA adapts by default': 3.998, 'QLoRA necessary weight matrices to match 16-bit full fine-tuning': 5.88}; weak=0
[generate] 6 chunks -> answer
```

## Project Files

- `mini rag/` — Minimal baseline (`mini_rag.py`) using `all-MiniLM-L6-v2`, NumPy cosine similarity, and Gemini generation.
- `pdf rag/ingest.py` — Incremental per-PDF ingestion (`ingest_pdf()`) with PDF text cleaning (de-hyphenation & banner stripping), sentence-aware overlapping chunking, deterministic chunk IDs, and persistent **ChromaDB** (`rag_db/`).
- `pdf rag/rag_engine.py` — Reusable `RAGEngine` supporting `dense`, `hybrid` (ChromaDB + `BM25Okapi` via Reciprocal Rank Fusion), and `hybrid_rerank` (`CrossEncoder` `ms-marco-MiniLM-L6-v2`) retrieval modes, live `refresh_index()`, deterministic `temperature=0.0` generation, and Gemini model fallback.
- `pdf rag/query.py` — Interactive CLI wrapper on top of `RAGEngine`.
- `pdf rag/agent.py` — **LangGraph** stateful agent (`condense → plan → retrieve → grade → generate / rewrite / abstain / chitchat`) with follow-up condensation, comparison decomposition, calibrated confidence gating (`min_rerank_score = -2.0`), non-regressing query rewriting, and verified `(source, Page)` citations.
- `pdf rag/app.py` — **Streamlit** chat UI with live agent trace (`st.status`), verified `Sources` expander, sidebar PDF list, optional `GEMINI_API_KEY` override, and 20-question session quota guard.
- `pdf rag/evaluate.py` & `pdf rag/eval_dataset.json` — 30-question evaluation suite (8 exact, 6 paraphrase, 6 multi-paper comparison, 4 follow-up with history, 6 traps: 4 in-domain + 2 out-of-domain) scoring retrieval metrics and **RAGAs** (`faithfulness`, `context_recall`).

## Quickstart

```powershell
# 1. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure API key
copy .env.example .env
# Add your GEMINI_API_KEY in .env

# 3. Ingest PDFs from "pdf rag/pdfs/" into ChromaDB
python "pdf rag\ingest.py"

# 4. Run the LangGraph RAG agent CLI (or classic query.py)
python "pdf rag\agent.py"

# 5. Run full evaluation (outputs saved to pdf rag/results/)
python "pdf rag\evaluate.py"
```

## Run the UI

```powershell
streamlit run "pdf rag/app.py"
```

The Streamlit app starts on a two-option setup screen:
- **Sample papers:** Queries the pre-indexed 5 arXiv papers in `pdf rag/rag_db/` with clickable example prompts and a trap question.
- **Upload your own PDFs:** Ingests up to 5 PDFs (max 20 MB each) into a per-session in-memory Chroma collection (`EphemeralClient`), keeping uploads isolated per session without modifying `pdf rag/rag_db/`.

## Corpus

Indexed **5 arXiv research papers** (`102` pages, `322` chunks total):

| Paper | Pages | Chunks |
|---|---:|---:|
| `Attention Is All You Need.pdf` | 15 | 38 |
| `Corrective Retrieval Augmented Generation (CRAG).pdf` | 16 | 52 |
| `LoRA- Low-Rank Adaptation of Large Language Models.pdf` | 26 | 84 |
| `QLoRA- Efficient Finetuning of Quantized LLMs.pdf` | 26 | 88 |
| `Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.pdf` | 19 | 60 |

## Evaluation Results

Evaluated across **30 test cases** (24 answerable + 6 unanswerable traps: 4 in-domain LLM traps + 2 out-of-domain traps) using `openai/gpt-oss-120b` via Groq (`reasoning_effort="low"`) + `all-MiniLM-L6-v2` as the RAGAs judge (`±1` page tolerance for `Recall@5` and `MRR`).

### Ablation Comparison

| System | Recall@5 | MRR | Trap Abstention | Faithfulness | Context Recall |
|---|---:|---:|---:|---:|---:|
| Dense Only | 0.812 | 0.622 | — | — | — |
| Hybrid (BM25 + RRF) | 0.792 | 0.764 | — | — | — |
| Hybrid + Rerank | 0.854 | 0.823 | 100.0% | 0.844 | 0.750 |
| Full LangGraph Agent | 0.854 | 0.733 | 100.0% | 0.771 | 0.729 |

### CrossEncoder Confidence Calibration (`hybrid_rerank`)

| Group | Min Score | Median Score | Max Score |
|---|---:|---:|---:|
| Answerable (`n=24`) | `-2.161` | `2.706` | `8.246` |
| Unanswerable Traps (`n=6`) | `-11.190` | `-4.230` | `-2.567` |

### What the Results Show

- **Reranking lifts both Recall@5 and MRR:** On the 5 arXiv papers, `Hybrid (BM25 + RRF)` improved `MRR` from `0.622` to `0.764`, and adding the CrossEncoder reranker lifted `Recall@5` to `0.854` and `MRR` to `0.823`.
- **100% trap abstention (including in-domain traps):** Both `Hybrid + Rerank` and `Full LangGraph Agent` abstained on all 6 traps (`100.0%`). In the agent, the reranker gate caught 5 of 6 traps; for `q28` (Mixtral), the planner's rewritten sub-query scored `0.378` and passed the gate, and the generator's grounding instruction produced the abstention — giving the agent two layers of defense (confidence gate and LLM grounding refusal). The `-2.0` threshold was calibrated on raw-question scores, whereas the agent gates on planner-rewritten sub-queries whose score distribution differs (`q28`: `-2.567` raw vs `0.378` rewritten; `q27` rewrite moved from `-3.477` to `-2.057`, close to the cutoff). The non-regressing rewrite guard also rejected lower-scoring rewrites on traps (`q25`, `q26`, `q29`) before abstaining.
- **Comparison decomposition prevents comparison abstentions:** Single-shot `Hybrid + Rerank` falsely abstained on 2 comparison questions (`q16`, `q19`), whereas the agent decomposed comparison queries into per-paper sub-queries and answered all 6 comparisons.
- **Faithfulness & MRR trade-offs:** The agent scored lower than `Hybrid + Rerank` on Faithfulness (`0.771` vs `0.844`) and MRR (`0.733` vs `0.823`). Measured on answered questions only (excluding abstentions, which RAGAs scores as `0`), faithfulness is `0.882` for the agent (21 answered) vs `0.920` for `Hybrid + Rerank` (22 answered). The agent's 3 false abstentions on single-document questions were: `q03` (a supporting chunk scored below `-2.0` and was dropped by the per-chunk confidence filter during context merging), `q14` (the planner's keyword rewrite dropped the question's `"why"` intent, so the right page was not retrieved), and `q12` (the right context was retrieved with context recall `1.0`, but the generator abstained). Round-robin source balancing on comparison queries also lowers MRR relative to pure score sorting. Agent latency ranged from `2.12s` to `57.06s` (median `9.52s`, including occasional Gemini `503` fallbacks).

### Limitations

- Moderate eval size (`n=30`, 6 traps), page-level gold labels with `±1` tolerance, agent recall is measured on its merged context rather than a plain top 5, and RAGAs scores reflect a single judge run (`openai/gpt-oss-120b` with `reasoning_effort="low"`).
- The `-2.0` threshold was tuned on the same 30-question set it is evaluated on (in-sample); there is no held-out set yet.
- The single-shot `Hybrid + Rerank` baseline receives no chat history on follow-up questions (`q21`–`q24`), while the agent condenses history.
- With `n=24` answerable questions and a single RAGAs judge run, differences of a few points are within noise.

### Known Issues & Future Work

- Use the confidence threshold only for the answer/abstain decision, not to drop individual chunks during context merging.
- For single-intent questions, retrieve with both the original question and the planner sub-query and merge the results, to avoid lossy rewrites.
- Strip paper titles (not only `.pdf` filenames) from sub-queries.
- Balance comparison context by sub-query/entity instead of by source file (e.g., `q24` pulled an irrelevant CRAG chunk into context).
- The citation verifier does not match markdown-formatted citations (e.g., `(*file.pdf*, page 5)` in `q15` verified `0` citations) and does not expand page ranges like `Pages 2-3`.
- Calibrate the gate on the agent's actual sub-query scores, and/or add an LLM relevance check for borderline scores.
- Use the stronger Gemini model first for final answer generation and keep the lite model for `condense`/`plan`/`rewrite` steps.
- De-hyphenation can incorrectly merge real compound words split across lines (e.g., `self-attention` becomes `selfattention`).
- Add a held-out evaluation set and unit tests for the chunker, citation verifier, and router.
- Broad summary questions can retrieve narrow sections; a future `overview` intent could target abstract/introduction pages.
- The `-2.0` confidence threshold was calibrated on arXiv papers; abstention behavior may differ on other document types.
