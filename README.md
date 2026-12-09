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
    G -->|weak & retries left| RW[rewrite]
    RW --> R
    G -->|weak & out of retries| AB[abstain]
    CH --> E((End))
    GEN --> E
    AB --> E
```

### Example `q15` Agent Trace (Confidence-Gated Rewrite Rescue)

```text
[condense] 'How does QLoRA reduce its memory footprint even further and how are adapters served?'
        -> 'How does QLoRA reduce the LoRA memory footprint even further and how are adapters served?'
[plan]     intent=single; 1 sub-query
[retrieve] 'QLoRA memory footprint reduction and adapter serving Gen_AI_and_DL.pdf'
        -> 4 chunks; top -2.605 (Gen_AI_and_DL.pdf, p.18)
[grade]    threshold=-1.5; best=-2.605; weak=1
[rewrite]  retry 1 -> 'QLoRA quantized low-rank adaptation memory footprint reduction adapter serving efficient LLM deployment generative artificial intelligence deep learning'
[retrieve] -> 4 chunks; top 2.692 (Gen_AI_and_DL.pdf, p.18)
[grade]    threshold=-1.5; best=2.692; weak=0
[generate] 3 chunks -> answer; 3 verified citation(s)
```

## Project Files

- `mini rag/` — Minimal baseline (`mini_rag.py`) using `all-MiniLM-L6-v2`, NumPy cosine similarity, and Gemini generation.
- `pdf rag/ingest.py` — Incremental per-PDF ingestion (`ingest_pdf()`) with sliding-window page chunking, deterministic chunk IDs, and persistent **ChromaDB** (`rag_db/`).
- `pdf rag/rag_engine.py` — Reusable `RAGEngine` supporting `dense`, `hybrid` (ChromaDB + `BM25Okapi` via Reciprocal Rank Fusion), and `hybrid_rerank` (`CrossEncoder` `ms-marco-MiniLM-L6-v2`) retrieval modes, live `refresh_index()`, and Gemini model fallback.
- `pdf rag/query.py` — Interactive CLI wrapper on top of `RAGEngine`.
- `pdf rag/agent.py` — **LangGraph** stateful agent (`condense → plan → retrieve → grade → generate / rewrite / abstain / chitchat`) with follow-up condensation, comparison decomposition, calibrated confidence gating (`min_rerank_score = -1.5`), bounded query rewriting, and verified `(source, Page)` citations.
- `pdf rag/evaluate.py` & `pdf rag/eval_dataset.json` — 18-question evaluation suite (6 exact, 4 paraphrase, 4 multi-doc comparison, 2 follow-up with history, 2 unanswerable traps) scoring retrieval metrics and **RAGAs** (`faithfulness`, `context_recall`).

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

## Evaluation Results

Evaluated across **18 test cases** (16 answerable + 2 out-of-scope traps) over 4 multi-topic PDFs (128 pages, 352 chunks) using `gemini-3.5-flash-lite` + `all-MiniLM-L6-v2` as the RAGAs judge (`±1` page tolerance for `Recall@5` and `MRR`).

### Ablation Comparison

| System | Recall@5 | MRR | Trap Abstention | Faithfulness | Context Recall |
|---|---:|---:|---:|---:|---:|
| Dense Only | 0.875 | 0.593 | — | — | — |
| Hybrid (BM25 + RRF) | 0.938 | 0.729 | — | — | — |
| Hybrid + Rerank | 0.812 | 0.544 | 100.0% | 0.938 | 0.875 |
| Full LangGraph Agent | 0.844 | 0.583 | 100.0% | 0.870 | 0.875 |

### CrossEncoder Confidence Calibration (`hybrid_rerank`)

| Group | Min Score | Median Score | Max Score |
|---|---:|---:|---:|
| Answerable (`n=16`) | `-4.992` | `1.681` | `5.040` |
| Unanswerable Traps (`n=2`) | `-11.168` | `-11.146` | `-11.124` |

### What the Results Show

- **Hybrid beats dense:** BM25 + RRF lifted `Recall@5` from `0.875` to `0.938` and `MRR` from `0.593` to `0.729`.
- **The agent never falsely abstained:** Single-shot `Hybrid + Rerank` wrongly abstained on a comparison question (`q11`). The agent returned an answer for all 16 answerable questions and still abstained on both traps (`100.0%`). Its rewrite loop also rescued `q15` (top rerank score `-2.605` → `+2.692` after one query rewrite).
- **Faithfulness:** The single-shot pipeline scored higher (`0.938` vs `0.870`). At `n=16` with a single LLM-judge run, that gap is largely noise (e.g. `q02` scored `0.0` for the agent vs `1.0` for the baseline on near-identical answers).
- **Reranker:** On this set it lowers `Recall@5` versus plain hybrid (`0.812` vs `0.938`); this may partly reflect duplicated pages across the PDFs, which page-level labels penalize. Its main value here is the confidence gate (`-1.5` cutoff) that drives rewrites and abstention.

### Limitations

Small eval set (`n=18`), only 2 traps (both off-topic), page-level gold labels with `±1` tolerance across PDFs with repeated topic cycles, and agent recall is measured on its merged context rather than a plain top 5.
