"""Two-stage Streamlit chat UI for the LangGraph Corrective RAG Agent."""
from __future__ import annotations

# Uncomment these two lines ONLY if Streamlit Community Cloud raises an
# "unsupported version of sqlite3" error (and uncomment pysqlite3-binary in requirements.txt).
# __import__("pysqlite3")
# import sys; sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")

import copy
import html
import logging
import os
from pathlib import Path
import sys
import tempfile
import time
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
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
load_dotenv()

# Editable metadata & model configuration
AUTHOR_NAME = "Naga Sai Praveen"
GITHUB_URL = "https://github.com/Praveen2458/RAG-Agent"
LLM_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")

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
    ("What is the exact loss function of DPO?", "trap"),
]

STEP_BADGE_CLASSES = {
    "condense": "rag-step-condense",
    "plan": "rag-step-plan",
    "retrieve": "rag-step-retrieve",
    "grade": "rag-step-grade",
    "rewrite": "rag-step-rewrite",
    "generate": "rag-step-generate",
    "abstain": "rag-step-abstain",
    "chitchat": "rag-step-chitchat",
}


def load_css() -> None:
    """Inject the custom SaaS stylesheet once per run."""
    css_path = APP_DIR / "assets" / "style.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _short_name(filename: str) -> str:
    """Return short display name for sample papers or filename stem for uploads."""
    return SAMPLE_LABELS.get(filename, Path(filename).stem)


def _shorten_display_filenames(text: str, sources: list[str] | None = None) -> str:
    """Replace full PDF filenames with short display names for rendering only."""
    candidates = set(SAMPLE_LABELS)
    if sources:
        candidates.update(s for s in sources if s)
    out = text
    for fname in sorted(candidates, key=len, reverse=True):
        if fname in out:
            out = out.replace(fname, _short_name(fname))
    return out


def _trim_snippet(text: str, max_chars: int = 180) -> str:
    """Collapse whitespace and trim snippet cleanly at the last full word."""
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean + ("…" if len(text or "") >= 240 else "")
    cut = clean[:max_chars].rsplit(" ", 1)[0] or clean[:max_chars]
    return cut + "…"


def _resolve_api_key(custom_key: str = "") -> str:
    """Resolve GEMINI_API_KEY in order: sidebar input, st.secrets, then environment."""
    if custom_key.strip():
        return custom_key.strip()
    try:
        secret_key = str(st.secrets["GEMINI_API_KEY"]).strip()
        if secret_key:
            return secret_key
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


@st.cache_resource(show_spinner=False)
def load_base_engine() -> RAGEngine:
    """Load shared models/client once and build the sample index on first startup if empty."""
    base = RAGEngine(llm_models=LLM_MODELS)
    if base.collection.count() == 0:
        pdfs_dir = Path(__file__).resolve().parent / "pdfs"
        with st.spinner("Building sample index (first startup only)..."):
            for pdf_path in sorted(pdfs_dir.glob("*.pdf")):
                ingest_pdf(
                    pdf_path,
                    collection=base.collection,
                    embedder=base.embedder,
                )
            base.refresh_index()
    return base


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


# ------------------------------------------------------------------ UI helpers
def render_hero() -> None:
    """Render landing hero badge, gradient headline, and subtitle."""
    st.markdown(
        """
        <section class="rag-hero">
          <div class="rag-badge">LangGraph &middot; Hybrid RAG &middot; RAGAs-evaluated</div>
          <h1 class="rag-headline">
            Ask your <span class="rag-gradient-text">PDFs</span> anything
          </h1>
          <p class="rag-subtitle">
            Upload any PDFs and ask questions with hybrid search, reranking, and a self-correcting LangGraph agent. Answers cite the exact file and page. Benchmarked on research papers.
          </p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_metrics() -> None:
    """Render evaluation metrics strip and dataset caption."""
    st.markdown(
        """
        <div class="rag-metrics">
          <div class="rag-stat-card">
            <div class="rag-stat-value">0.854</div>
            <div class="rag-stat-label">Recall@5</div>
          </div>
          <div class="rag-stat-card">
            <div class="rag-stat-value">0.823</div>
            <div class="rag-stat-label">MRR</div>
          </div>
          <div class="rag-stat-card">
            <div class="rag-stat-value">6/6</div>
            <div class="rag-stat-label">Traps abstained</div>
          </div>
        </div>
        <p class="rag-metrics-caption">Retrieval metrics (hybrid + rerank) &middot; 30 questions over 5 arXiv papers.</p>
        """,
        unsafe_allow_html=True,
    )


def render_features() -> None:
    """Render 2x2 capability grid below the metrics strip."""
    st.markdown(
        """
        <div class="rag-feature-grid">
          <div class="rag-feature-card">
            <div class="rag-feature-title">&#x1F50D; Hybrid Search</div>
            <p class="rag-feature-desc">BM25 + dense vectors fused with Reciprocal Rank Fusion (RRF).</p>
          </div>
          <div class="rag-feature-card">
            <div class="rag-feature-title">&#x2696;&#xFE0F; CrossEncoder Reranking</div>
            <p class="rag-feature-desc">Confidence-gated ms-marco reranker filters weak chunks.</p>
          </div>
          <div class="rag-feature-card">
            <div class="rag-feature-title">&#x1F504; Self-Correcting Agent</div>
            <p class="rag-feature-desc">Condenses follow-ups, rewrites weak queries, retries, or abstains.</p>
          </div>
          <div class="rag-feature-card">
            <div class="rag-feature-title">&#x1F4CE; Verified Citations</div>
            <p class="rag-feature-desc">Citations are checked against the pages actually retrieved.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_trace(trace: list[dict]) -> str:
    """Build HTML for the vertical agent trace timeline."""
    rows: list[str] = []
    for entry in trace:
        step = str(entry.get("step", "step")).lower()
        badge_cls = STEP_BADGE_CLASSES.get(step, "rag-step-condense")
        detail = html.escape(str(entry.get("detail", "")))
        rows.append(
            '<div class="rag-trace-row">'
            f'<span class="rag-step-badge {badge_cls}">{html.escape(step)}</span>'
            f'<span class="rag-trace-detail">{detail}</span>'
            "</div>"
        )
    return '<div class="rag-timeline">' + "".join(rows) + "</div>"


def render_citation_chips(citations: list[dict]) -> None:
    """Render rounded citation chips directly below the answer."""
    if not citations:
        return
    chips = "".join(
        f'<span class="rag-chip">{html.escape(_short_name(c["source"]))} &middot; p.{int(c["page"])}</span>'
        for c in citations
    )
    st.markdown(f'<div class="rag-chips">{chips}</div>', unsafe_allow_html=True)


def render_footer() -> None:
    """Render compact centered footer on both screens."""
    author = html.escape(AUTHOR_NAME)
    url = html.escape(GITHUB_URL, quote=True)
    st.markdown(
        f'<div class="rag-footer">Built by {author} &middot; '
        f'<a href="{url}" target="_blank" rel="noopener noreferrer">GitHub</a></div>',
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------ screens
def setup_screen(base: RAGEngine) -> None:
    """Render Stage 1: landing hero, sample vs upload cards, metrics, and features."""
    render_hero()

    col_sample, col_upload = st.columns(2, gap="medium")

    with col_sample:
        with st.container(key="opt_sample"):
            pills_html = "".join(
                f'<span class="rag-sample-pill">{html.escape(label)}</span>'
                for label in SAMPLE_LABELS.values()
            )
            st.markdown(
                """
                <div class="rag-card-head">
                  <span class="rag-card-icon">&#x1F4DA;</span>
                  <h3 class="rag-card-title">Try sample papers</h3>
                </div>
                <p class="rag-card-desc">Explore 5 pre-indexed arXiv papers right away with curated example prompts.</p>
                """
                + f'<div class="rag-sample-pills">{pills_html}</div>',
                unsafe_allow_html=True,
            )
            if st.button("Try with sample papers", type="primary", width="stretch"):
                st.session_state.mode = "sample"
                st.session_state.agent = RAGAgent(base)
                st.session_state.stage = "chat"
                st.session_state.messages = []
                st.session_state.message_meta = {}
                st.rerun()

    with col_upload:
        with st.container(key="opt_upload"):
            st.markdown(
                """
                <div class="rag-card-head">
                  <span class="rag-card-icon">&#x1F4C4;</span>
                  <h3 class="rag-card-title">Upload your own PDFs</h3>
                </div>
                <p class="rag-card-desc">Ingest up to 5 PDFs (20 MB each) into an isolated in-memory session index.</p>
                """,
                unsafe_allow_html=True,
            )
            uploads = st.file_uploader(
                "Upload PDF files (max 5 files, 20 MB each)",
                type="pdf",
                accept_multiple_files=True,
                label_visibility="collapsed",
                key=f"setup_uploads_{st.session_state.setup_uploader_nonce}",
            )
            process_clicked = st.button("Process documents", width="stretch")

    if process_clicked or st.session_state.upload_summary:
        with st.container(key="upload_status_card"):
            if process_clicked:
                if not uploads:
                    st.warning("Select at least one PDF first.")
                else:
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
                st.table(
                    table_rows,
                    alt="Summary of uploaded PDFs showing file name, page count, and extracted chunks",
                )
                for r in summary:
                    if r["Chunks"] == 0:
                        st.warning(f"`{r['File']}`: No extractable text (scanned PDF?)")

                valid_docs = sum(1 for r in summary if r["Chunks"] > 0)
                if st.button(
                    "Start chatting",
                    type="primary",
                    disabled=(valid_docs == 0),
                    width="stretch",
                ):
                    st.session_state.mode = "upload"
                    st.session_state.stage = "chat"
                    st.session_state.messages = []
                    st.session_state.message_meta = {}
                    st.rerun()

    render_metrics()
    render_features()
    render_footer()


def sidebar(agent: RAGAgent):
    """Render chat sidebar with documents, upload controls, key override, and quota."""
    engine = agent.engine
    with st.sidebar:
        st.markdown('<div class="rag-sidebar-label">Documents</div>', unsafe_allow_html=True)
        counts = _doc_chunk_counts(engine)
        if counts:
            for src in sorted(counts):
                label = _short_name(src)
                c1, c2 = st.columns([5, 1], vertical_alignment="center")
                c1.markdown(
                    f'<div class="rag-doc-row">'
                    f'<div class="rag-doc-name">{html.escape(label)}</div>'
                    f'<div class="rag-doc-meta">{counts[src]} chunks</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if st.session_state.mode == "upload":
                    if c2.button("", icon=":material/close:", key=f"rm_{src}", help=f"Remove {src}"):
                        engine.collection.delete(where={"source": src})
                        engine.refresh_index()
                        st.rerun()
        else:
            st.caption("No documents currently indexed.")

        if st.session_state.mode == "upload":
            notice = st.session_state.sidebar_notice
            if notice:
                kind, text = notice
                getattr(st, kind)(text)
                st.session_state.sidebar_notice = None

            st.markdown('<div class="rag-sidebar-label">Add more PDFs</div>', unsafe_allow_html=True)
            more_files = st.file_uploader(
                "Add more PDFs",
                type="pdf",
                accept_multiple_files=True,
                label_visibility="collapsed",
                key=f"add_more_pdfs_{st.session_state.add_uploader_nonce}",
            )
            if more_files and st.button("Process added PDFs", width="stretch"):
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

        st.markdown('<div class="rag-sidebar-label">Session</div>', unsafe_allow_html=True)
        if st.button("Clear chat", width="stretch"):
            st.session_state.messages = []
            st.session_state.message_meta = {}
            st.rerun()

        st.markdown('<div class="rag-sidebar-label">API &amp; Quota</div>', unsafe_allow_html=True)
        st.text_input(
            "Your Gemini API key (optional)",
            key="custom_api_key",
            type="password",
            placeholder="Optional",
            help="If left blank, the app uses the server's key.",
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


def render_answer(answer: str, meta: dict, show_trace: bool = True) -> None:
    """Render optional collapsed trace, answer body, citation chips, Sources, and caption."""
    trace = meta.get("trace") or []
    if show_trace and trace:
        with st.expander(f"Agent trace ({len(trace)} steps)", expanded=False):
            st.markdown(render_trace(trace), unsafe_allow_html=True)

    intent = meta.get("intent", "unknown")
    citations = meta.get("citations") or []
    known_sources = [c["source"] for c in citations]
    agent_obj = st.session_state.get("agent")
    if agent_obj is not None:
        known_sources.extend((m or {}).get("source", "") for m in agent_obj.engine.all_metas)
    st.markdown(_shorten_display_filenames(answer, known_sources))

    if intent != "chitchat" and citations:
        render_citation_chips(citations)
        with st.expander(f"Sources ({len(citations)})"):
            for cit in citations:
                st.markdown(
                    f"**{_short_name(cit['source'])}** — Page {cit['page']} "
                    f"(score: `{cit['score']:.2f}`)"
                )
                st.caption(_trim_snippet(cit["snippet"]))

    if meta.get("abstained"):
        st.markdown(
            '<div class="rag-abstention">No confident answer found in your documents.</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="rag-meta-caption">Intent: {html.escape(str(intent))} &middot; '
        f'Latency: {meta.get("latency_s", 0.0)}s</div>',
        unsafe_allow_html=True,
    )


def chat_screen(agent: RAGAgent) -> None:
    """Render Stage 2: top bar, chat bubbles, starter pills, and live agent execution."""
    quota_slot = sidebar(agent)
    doc_count = len(_doc_chunk_counts(agent.engine))
    mode_badge = (
        "Sample papers"
        if st.session_state.mode == "sample"
        else f"Your documents · {doc_count} file{'s' if doc_count != 1 else ''}"
    )

    bar_col, reset_col = st.columns([5.2, 1.3], vertical_alignment="center")
    with bar_col:
        st.markdown(
            f'<div class="rag-topbar">'
            f'<span class="rag-brand">RAG-Agent</span>'
            f'<span class="rag-mode-badge">{html.escape(mode_badge)}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with reset_col:
        if st.button("New session", icon=":material/restart_alt:", width="stretch"):
            _reset_to_setup()
            st.rerun()

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and idx in st.session_state.message_meta:
                render_answer(msg["content"], st.session_state.message_meta[idx], show_trace=True)
            else:
                st.markdown(msg["content"])

    empty_hint_slot = st.empty()
    if not st.session_state.messages and not st.session_state.pending_question:
        with empty_hint_slot.container():
            if st.session_state.mode == "sample":
                st.caption("Try an example question:")
                with st.container(horizontal=True, wrap=True, gap="small", key="example_pills"):
                    for i, (q_text, tag) in enumerate(EXAMPLE_QUESTIONS):
                        btn_label = f"[trap] {q_text}" if tag else q_text
                        if st.button(btn_label, key=f"ex_{i}", width="content"):
                            st.session_state.pending_question = q_text
                            st.rerun()
            else:
                st.markdown(
                    '<div class="rag-hint-card">'
                    "Ask about a specific detail, or compare two documents."
                    "</div>",
                    unsafe_allow_html=True,
                )

    if st.session_state.question_count >= MAX_QUESTIONS_PER_SESSION:
        st.warning(
            f"Session limit of {MAX_QUESTIONS_PER_SESSION} questions reached to protect API quota. "
            "Refresh the page to start a new session."
        )
        render_footer()
        return

    typed = st.chat_input("Ask a question about your documents...")
    question = typed or st.session_state.pending_question
    st.session_state.pending_question = None

    if not question:
        render_footer()
        return

    empty_hint_slot.empty()
    previous_messages = list(st.session_state.messages)

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        live_trace: list[dict] = []
        with st.status("Thinking...", expanded=True) as status:
            trace_slot = st.empty()

            def on_step(step_info: dict) -> None:
                live_trace.append(step_info)
                trace_slot.markdown(render_trace(live_trace), unsafe_allow_html=True)

            try:
                t0 = time.perf_counter()
                result = agent.run(question, history=previous_messages, on_step=on_step)
                elapsed = time.perf_counter() - t0
                logger.info(
                    "agent.run finished in %.2fs (mode=%s, intent=%s, abstained=%s)",
                    elapsed,
                    st.session_state.mode,
                    result.get("intent", "unknown"),
                    result.get("abstained", False),
                )
                status.update(
                    label=f"Agent trace ({len(live_trace)} steps)",
                    state="complete",
                    expanded=False,
                )
            except Exception as err:
                status.update(label="Error", state="error", expanded=False)
                st.error(f"Could not complete request: {err}")
                render_footer()
                return

        answer = result.get("answer", "")
        meta = {
            "citations": result.get("citations", []),
            "abstained": result.get("abstained", False),
            "latency_s": result.get("latency_s", 0.0),
            "intent": result.get("intent", "unknown"),
            "trace": list(live_trace),
        }
        render_answer(answer, meta, show_trace=False)

    st.session_state.messages.append({"role": "user", "content": question})
    assistant_idx = len(st.session_state.messages)
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.message_meta[assistant_idx] = meta
    st.session_state.question_count += 1
    quota_slot.caption(
        f"Questions used: {st.session_state.question_count}/{MAX_QUESTIONS_PER_SESSION}"
    )
    render_footer()


def main() -> None:
    st.set_page_config(
        page_title="RAG-Agent · Ask your PDFs",
        page_icon=":material/auto_stories:",
        layout="wide",
    )
    load_css()
    _init_state()

    active_key = _resolve_api_key(st.session_state.custom_api_key)
    if not active_key:
        render_hero()
        st.info(
            "No `GEMINI_API_KEY` found in the environment or `st.secrets`. "
            "Enter a `GEMINI_API_KEY` below to initialize the engine."
        )
        entered = st.text_input("GEMINI_API_KEY", type="password").strip()
        if entered:
            st.session_state.custom_api_key = entered
            st.rerun()
        render_footer()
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
