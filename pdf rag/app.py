"""Two-stage Streamlit chat UI for the LangGraph Corrective RAG Agent."""
from __future__ import annotations

import copy
import logging
import os
from pathlib import Path
import sys
import tempfile
import uuid

import chromadb
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from agent import RAGAgent  # noqa: E402
from ingest import ingest_pdf  # noqa: E402
from rag_engine import RAGEngine  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
load_dotenv()

LLM_MODELS = ("gemini-3.5-flash", "gemini-3.5-flash-lite")
MAX_QUESTIONS_PER_SESSION = 20
MAX_UPLOAD_FILES = 5
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB

SAMPLE_LABELS = {
    "Attention Is All You Need.pdf": "Attention Is All You Need",
    "Corrective Retrieval Augmented Generation (CRAG).pdf": "CRAG",
    "LoRA- Low-Rank Adaptation of Large Language Models.pdf": "LoRA",
    "QLoRA- Efficient Finetuning of Quantized LLMs.pdf": "QLoRA",
    "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.pdf": "RAG (Lewis et al.)",
}

EXAMPLE_QUESTIONS = [
    ("How much did LoRA reduce training VRAM and checkpoint size on GPT-3 175B?", None),
    ("What three actions does CRAG take based on retrieval confidence?", None),
    ("Compare how standard LoRA and QLoRA differ in base weight precision and memory footprint.", None),
    ("Why does the Transformer scale dot-product attention by 1/sqrt(d_k)?", None),
    ("What is the exact loss function of DPO?", "Trap question: should abstain"),
]


def _short_name(filename: str) -> str:
    """Return short display name for sample papers or filename stem for uploads."""
    return SAMPLE_LABELS.get(filename, Path(filename).stem)


def _trim_snippet(text: str, max_chars: int = 180) -> str:
    """Collapse whitespace and trim snippet cleanly at the last full word."""
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean + ("…" if len(text or "") >= 240 else "")
    cut = clean[:max_chars].rsplit(" ", 1)[0] or clean[:max_chars]
    return cut + "…"


def _resolve_api_key(custom_key: str = "") -> str:
    """Resolve GEMINI_API_KEY from custom input, environment, or st.secrets."""
    if custom_key.strip():
        return custom_key.strip()
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


@st.cache_resource
def load_base_engine() -> RAGEngine:
    """Load the shared embedder, reranker, Gemini client, and persistent rag_db once."""
    return RAGEngine(llm_models=LLM_MODELS)


def _init_state() -> None:
    """Initialize Streamlit session state keys once per session."""
    defaults = {
        "stage": "setup",
        "mode": None,
        "messages": [],
        "message_meta": {},
        "question_count": 0,
        "pending_question": None,
        "upload_summary": [],
        "sidebar_notice": None,
        "add_uploader_nonce": 0,
        "setup_uploader_nonce": 0,
        "custom_api_key": "",
        "active_api_key": "",
        "session_engine": None,
        "agent": None,
        "collection_name": None,
        "temp_dir": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _ensure_upload_agent(base: RAGEngine) -> tuple[RAGEngine, RAGAgent]:
    """Create a per-session in-memory engine and agent without reloading models."""
    if st.session_state.session_engine is not None and st.session_state.mode == "upload":
        return st.session_state.session_engine, st.session_state.agent

    session_engine = copy.copy(base)
    coll_name = f"session_{uuid.uuid4().hex[:12]}"
    session_collection = chromadb.EphemeralClient().get_or_create_collection(
        name=coll_name,
        metadata={"hnsw:space": "cosine"},
    )
    session_engine.collection = session_collection
    session_engine.refresh_index()

    agent = RAGAgent(session_engine)
    st.session_state.session_engine = session_engine
    st.session_state.agent = agent
    st.session_state.collection_name = coll_name
    if st.session_state.temp_dir is None:
        st.session_state.temp_dir = tempfile.TemporaryDirectory()
    return session_engine, agent


def _validate_uploads(files: list) -> str | None:
    """Validate uploaded PDF count and individual file sizes."""
    if len(files) > MAX_UPLOAD_FILES:
        return f"Please upload at most {MAX_UPLOAD_FILES} PDFs at a time (got {len(files)})."
    oversized = [f.name for f in files if f.size > MAX_FILE_SIZE_BYTES]
    if oversized:
        return f"These files exceed the 20 MB limit: {', '.join(oversized)}"
    return None


def ingest_files(files: list, session_engine: RAGEngine) -> list[dict]:
    """Save uploaded PDFs to session temp dir and ingest into the in-memory collection."""
    if st.session_state.temp_dir is None:
        st.session_state.temp_dir = tempfile.TemporaryDirectory()
    tmp_root = Path(st.session_state.temp_dir.name)

    progress = st.progress(0.0)
    status_line = st.empty()
    rows: list[dict] = []

    for idx, uploaded in enumerate(files, start=1):
        fname = Path(uploaded.name).name
        status_line.info(f"Chunking and embedding `{fname}` ({idx}/{len(files)})...")
        dest_path = tmp_root / fname
        dest_path.write_bytes(uploaded.getvalue())

        pages = len(PdfReader(dest_path).pages)
        chunks = ingest_pdf(
            dest_path,
            collection=session_engine.collection,
            embedder=session_engine.embedder,
        )
        rows.append({"File": fname, "Pages": pages, "Chunks": chunks})
        progress.progress(idx / len(files))

    session_engine.refresh_index()
    status_line.empty()
    return rows


def _reset_to_setup() -> None:
    """Reset session state back to Stage 1 setup screen."""
    if st.session_state.collection_name and st.session_state.session_engine is not None:
        try:
            chromadb.EphemeralClient().delete_collection(st.session_state.collection_name)
        except Exception:
            pass
    if st.session_state.temp_dir is not None:
        try:
            st.session_state.temp_dir.cleanup()
        except Exception:
            pass
    for key in (
        "mode",
        "session_engine",
        "agent",
        "collection_name",
        "temp_dir",
        "pending_question",
    ):
        st.session_state[key] = None
    st.session_state.stage = "setup"
    st.session_state.messages = []
    st.session_state.message_meta = {}
    st.session_state.upload_summary = []
    st.session_state.sidebar_notice = None
    st.session_state.add_uploader_nonce += 1
    st.session_state.setup_uploader_nonce += 1


def _doc_chunk_counts(engine: RAGEngine) -> dict[str, int]:
    """Count indexed chunks per source filename from engine metadata."""
    counts: dict[str, int] = {}
    for meta in engine.all_metas:
        src = (meta or {}).get("source", "unknown")
        counts[src] = counts.get(src, 0) + 1
    return counts


def setup_screen(base: RAGEngine) -> None:
    """Render Stage 1: sample-paper quickstart or custom PDF upload & ingestion."""
    st.title("RAG-Agent")
    st.write(
        "Ask questions across research PDFs with hybrid search, reranking, "
        "and a self-correcting LangGraph agent. Answers include page citations."
    )

    col_sample, col_upload = st.columns(2, gap="large")

    with col_sample:
        st.subheader("Option A: Sample Research Papers")
        for label in SAMPLE_LABELS.values():
            st.markdown(f"- {label}")
        if st.button("Try with sample papers", type="primary", use_container_width=True):
            st.session_state.mode = "sample"
            st.session_state.agent = RAGAgent(base)
            st.session_state.stage = "chat"
            st.session_state.messages = []
            st.session_state.message_meta = {}
            st.rerun()

    with col_upload:
        st.subheader("Option B: Upload Your Own PDFs")
        uploads = st.file_uploader(
            "Upload up to 5 PDFs (max 20 MB each)",
            type="pdf",
            accept_multiple_files=True,
            key=f"setup_uploads_{st.session_state.setup_uploader_nonce}",
        )
        if st.button("Process documents", use_container_width=True):
            if not uploads:
                st.warning("Select at least one PDF first.")
            else:
                # Deduplicate within the selection and skip already-indexed PDFs.
                existing = (
                    set(_doc_chunk_counts(st.session_state.session_engine))
                    if st.session_state.session_engine is not None
                    else set()
                )
                seen: set[str] = set()
                unique_new: list = []
                dupes: list[str] = []
                for f in uploads:
                    fname = Path(f.name).name
                    if fname in seen or fname in existing:
                        dupes.append(fname)
                        continue
                    seen.add(fname)
                    unique_new.append(f)

                if dupes:
                    st.info(f"Already indexed (skipped): {', '.join(dict.fromkeys(dupes))}")

                if unique_new:
                    if len(existing) + len(unique_new) > MAX_UPLOAD_FILES:
                        st.error(
                            f"Maximum {MAX_UPLOAD_FILES} PDFs allowed per session "
                            f"(currently {len(existing)} indexed)."
                        )
                    else:
                        err = _validate_uploads(unique_new)
                        if err:
                            st.error(err)
                        else:
                            session_engine, _ = _ensure_upload_agent(base)
                            new_rows = ingest_files(unique_new, session_engine)
                            st.session_state.upload_summary.extend(new_rows)
                            st.session_state.setup_uploader_nonce += 1
                            st.rerun()

        summary = st.session_state.upload_summary
        if summary:
            table_rows = [
                {
                    "File": r["File"],
                    "Pages": r["Pages"],
                    "Chunks": r["Chunks"] if r["Chunks"] > 0 else "0 (No text)",
                }
                for r in summary
            ]
            st.table(table_rows)
            for r in summary:
                if r["Chunks"] == 0:
                    st.warning(f"`{r['File']}`: No extractable text (scanned PDF?)")

            valid_docs = sum(1 for r in summary if r["Chunks"] > 0)
            if st.button(
                "Start chatting",
                type="primary",
                disabled=(valid_docs == 0),
                use_container_width=True,
            ):
                st.session_state.mode = "upload"
                st.session_state.stage = "chat"
                st.session_state.messages = []
                st.session_state.message_meta = {}
                st.rerun()


def sidebar(agent: RAGAgent):
    """Render chat sidebar with documents, upload controls, key override, and quota."""
    engine = agent.engine
    with st.sidebar:
        st.header("Documents")
        counts = _doc_chunk_counts(engine)
        if counts:
            for src in sorted(counts):
                label = _short_name(src)
                if st.session_state.mode == "upload":
                    c1, c2 = st.columns([5, 1])
                    c1.markdown(f"**{label}** ({counts[src]} chunks)")
                    if c2.button("✕", key=f"rm_{src}", help=f"Remove {src}"):
                        engine.collection.delete(where={"source": src})
                        engine.refresh_index()
                        st.rerun()
                else:
                    st.markdown(f"- **{label}** ({counts[src]} chunks)")
        else:
            st.caption("No documents currently indexed.")

        if st.session_state.mode == "upload":
            notice = st.session_state.sidebar_notice
            if notice:
                kind, text = notice
                getattr(st, kind)(text)
                st.session_state.sidebar_notice = None

            more_files = st.file_uploader(
                "Add more PDFs",
                type="pdf",
                accept_multiple_files=True,
                key=f"add_more_pdfs_{st.session_state.add_uploader_nonce}",
            )
            if more_files and st.button("Process added PDFs", use_container_width=True):
                existing = set(counts)
                seen: set[str] = set()
                new_files: list = []
                skipped: list[str] = []
                for f in more_files:
                    fname = Path(f.name).name
                    if fname in seen or fname in existing:
                        skipped.append(fname)
                        continue
                    seen.add(fname)
                    new_files.append(f)

                if len(existing) + len(new_files) > MAX_UPLOAD_FILES:
                    st.error(
                        f"Maximum {MAX_UPLOAD_FILES} PDFs allowed per session "
                        f"(currently {len(existing)} indexed)."
                    )
                elif not new_files:
                    st.session_state.sidebar_notice = (
                        "warning",
                        f"Already indexed (skipped): {', '.join(dict.fromkeys(skipped))}. "
                        "Remove with ✕ first to re-upload.",
                    )
                    st.session_state.add_uploader_nonce += 1
                    st.rerun()
                else:
                    err = _validate_uploads(new_files)
                    if err:
                        st.error(err)
                    else:
                        rows = ingest_files(new_files, engine)
                        added = [f"`{r['File']}` ({r['Chunks']} chunks)" for r in rows if r["Chunks"] > 0]
                        empty = [r["File"] for r in rows if r["Chunks"] == 0]
                        parts = []
                        if added:
                            parts.append("Added " + ", ".join(added) + ".")
                        if empty:
                            parts.append(
                                "No extractable text (scanned PDF?): " + ", ".join(empty) + "."
                            )
                        if skipped:
                            parts.append(
                                "Already indexed (skipped): "
                                + ", ".join(dict.fromkeys(skipped))
                                + "."
                            )
                        kind = "warning" if empty and not added else "success"
                        st.session_state.sidebar_notice = (kind, " ".join(parts))
                        st.session_state.add_uploader_nonce += 1
                        st.rerun()

        st.divider()
        if st.button("Switch to sample papers / upload mode", use_container_width=True):
            _reset_to_setup()
            st.rerun()

        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.message_meta = {}
            st.rerun()

        st.text_input(
            "GEMINI_API_KEY (optional)",
            key="custom_api_key",
            type="password",
            placeholder="Uses env / secrets if blank",
        )

        quota_slot = st.empty()
        quota_slot.caption(
            f"Questions used: {st.session_state.question_count}/{MAX_QUESTIONS_PER_SESSION}"
        )

        with st.expander("How it works", expanded=False):
            st.markdown(
                "- **Hybrid + RRF:** Combines `BM25Okapi` lexical search and dense ChromaDB vectors.\n"
                "- **Rerank + Gate:** CrossEncoder scores chunks; low-confidence results trigger retries or abstention.\n"
                "- **LangGraph Agent:** Runs `condense → plan → retrieve → grade → rewrite / generate / abstain`."
            )
    return quota_slot


def render_answer(answer: str, meta: dict) -> None:
    """Render assistant answer, conditional Sources expander, abstention note, and caption."""
    st.markdown(answer)
    intent = meta.get("intent", "unknown")
    citations = meta.get("citations") or []

    if intent != "chitchat":
        with st.expander(f"Sources ({len(citations)})"):
            if citations:
                for cit in citations:
                    st.markdown(
                        f"**{_short_name(cit['source'])}** — Page {cit['page']} "
                        f"(score: `{cit['score']:.2f}`)"
                    )
                    st.caption(_trim_snippet(cit["snippet"]))
            else:
                st.caption("No verified citations matched this response.")

    if meta.get("abstained"):
        st.info("No confident answer found in your documents.")

    st.caption(f"Intent: {intent} · Latency: {meta.get('latency_s', 0.0)}s")


def chat_screen(agent: RAGAgent) -> None:
    """Render Stage 2: chat history, empty-state examples/hints, and live agent execution."""
    quota_slot = sidebar(agent)

    mode_tag = "Sample Papers" if st.session_state.mode == "sample" else "Uploaded PDFs (Session)"
    title_col, home_col = st.columns([6, 1])
    with title_col:
        st.title("RAG-Agent")
        st.caption(f"Mode: {mode_tag}")
    with home_col:
        st.write("")
        if st.button("🏠 Home", use_container_width=True):
            _reset_to_setup()
            st.rerun()

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and idx in st.session_state.message_meta:
                render_answer(msg["content"], st.session_state.message_meta[idx])
            else:
                st.markdown(msg["content"])

    empty_hint_slot = st.empty()
    if not st.session_state.messages and not st.session_state.pending_question:
        with empty_hint_slot.container():
            if st.session_state.mode == "sample":
                st.markdown("**Try an example question:**")
                for i, (q_text, tag) in enumerate(EXAMPLE_QUESTIONS):
                    btn_label = f"{tag}: {q_text}" if tag else q_text
                    if st.button(btn_label, key=f"ex_{i}", use_container_width=True):
                        st.session_state.pending_question = q_text
                        st.rerun()
            else:
                st.info("Ask about a specific detail, or compare two documents.")

    if st.session_state.question_count >= MAX_QUESTIONS_PER_SESSION:
        st.warning(
            f"Session limit of {MAX_QUESTIONS_PER_SESSION} questions reached to protect API quota. "
            "Refresh the page to start a new session."
        )
        return

    typed = st.chat_input("Ask a question about your documents...")
    question = typed or st.session_state.pending_question
    st.session_state.pending_question = None
    if not question:
        return

    # Clear starter prompts as soon as a question is submitted.
    empty_hint_slot.empty()

    previous_messages = list(st.session_state.messages)

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.status("Thinking...", expanded=True) as status:
            def on_step(step_info: dict) -> None:
                status.write(f"**[{step_info['step']}]** {step_info['detail']}")

            try:
                result = agent.run(question, history=previous_messages, on_step=on_step)
                status.update(label="Done", state="complete", expanded=False)
            except Exception as err:
                status.update(label="Error", state="error", expanded=False)
                st.error(f"Could not complete request: {err}")
                return

        answer = result.get("answer", "")
        meta = {
            "citations": result.get("citations", []),
            "abstained": result.get("abstained", False),
            "latency_s": result.get("latency_s", 0.0),
            "intent": result.get("intent", "unknown"),
        }
        render_answer(answer, meta)

    st.session_state.messages.append({"role": "user", "content": question})
    assistant_idx = len(st.session_state.messages)
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.message_meta[assistant_idx] = meta
    st.session_state.question_count += 1
    quota_slot.caption(
        f"Questions used: {st.session_state.question_count}/{MAX_QUESTIONS_PER_SESSION}"
    )


def main() -> None:
    st.set_page_config(page_title="RAG-Agent", layout="wide")
    _init_state()

    active_key = _resolve_api_key(st.session_state.custom_api_key)
    if not active_key:
        st.title("RAG-Agent")
        st.info(
            "No `GEMINI_API_KEY` found in the environment or `st.secrets`. "
            "Enter a `GEMINI_API_KEY` below to initialize the engine."
        )
        entered = st.text_input("GEMINI_API_KEY", type="password").strip()
        if entered:
            st.session_state.custom_api_key = entered
            st.rerun()
        return

    os.environ["GEMINI_API_KEY"] = active_key
    base = load_base_engine()

    # Keep active Gemini client synced if user provides or updates a sidebar key.
    if st.session_state.active_api_key != active_key:
        base.llm_client = genai.Client(api_key=active_key)
        if st.session_state.session_engine is not None:
            st.session_state.session_engine.llm_client = base.llm_client
        st.session_state.active_api_key = active_key

    if st.session_state.stage == "setup" or st.session_state.agent is None:
        setup_screen(base)
    else:
        chat_screen(st.session_state.agent)


if __name__ == "__main__":
    main()
