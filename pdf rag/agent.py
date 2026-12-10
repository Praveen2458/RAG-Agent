"""LangGraph agent on top of RAGEngine.

Flow:
    condense -> plan -> (chitchat | retrieve -> grade -> generate | rewrite -> retrieve ... | abstain)

- condense : resolve pronouns / follow-ups into a standalone question (skipped if no history)
- plan     : route (chitchat / single / comparison) + decompose into sub-queries
- retrieve : engine.retrieve() (hybrid + RRF + CrossEncoder) once per sub-query
- grade    : reranker-score confidence check per sub-query
- rewrite  : bounded retry; rewrites only the weak sub-queries
- generate : engine.generate_answer() on the merged, source-balanced context
- abstain  : deterministic "not found" when confidence stays low after retries

Memory: the caller owns the chat history (e.g. st.session_state) and passes it to run().
"""
from __future__ import annotations

import json
import logging
import operator
import re
import time
from dataclasses import dataclass
from typing import Annotated, Callable, TypedDict

from google.genai import errors, types
from langgraph.graph import END, START, StateGraph

from rag_engine import RAGEngine

logger = logging.getLogger(__name__)
ABSTAIN_MESSAGE = "I cannot find that in the provided documents."


def is_abstention(answer: str) -> bool:
    """True if an answer is an abstention (works for agent- and LLM-produced ones)."""
    return "cannot find that in the provided documents" in (answer or "").lower()


@dataclass
class AgentConfig:
    # CrossEncoder confidence gate calibrated on eval_part1_1 (in-domain traps <= -2.567).
    min_rerank_score: float = -2.0
    max_retries: int = 1           # bounded rewrite/re-retrieve loop
    max_sub_queries: int = 3
    per_query_k: int = 4           # reranked chunks kept per sub-query
    final_k: int = 6               # chunks passed to the generator
    fetch_k: int = 15              # candidates fed to the reranker
    history_messages: int = 6      # last N chat messages used for condensing


class AgentState(TypedDict, total=False):
    question: str
    history: list[dict]                  # [{"role": "user"|"assistant", "content": str}]
    standalone: str
    intent: str                          # chitchat | single | comparison
    sub_queries: list[str]
    pending: list[str]                   # sub-queries still to retrieve
    rewrite_origins: dict[str, str]      # {rewritten_query: original_query}
    hits_by_query: dict[str, list[dict]]
    weak: list[str]                      # sub-queries below the confidence gate
    attempt: int
    context: list[dict]                  # final chunks given to the generator
    answer: str
    citations: list[dict]                # verified (cited AND retrieved) source/page pairs
    abstained: bool
    trace: Annotated[list[dict], operator.add]


def _step(step: str, detail: str, **data) -> dict:
    return {"step": step, "detail": detail, "data": data}


def _parse_json(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except Exception:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except Exception:
                return None
    return None


class RAGAgent:
    def __init__(self, engine: RAGEngine, config: AgentConfig | None = None) -> None:
        self.engine = engine
        self.cfg = config or AgentConfig()
        self.graph = self._build_graph()

    # ------------------------------------------------------------------ helpers
    def _llm(self, prompt: str, json_mode: bool = False) -> str:
        """Gemini call reusing the engine's client + model fallback chain."""
        if not self.engine.llm_models:
            raise ValueError("llm_models must not be empty")
        cfg = types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json" if json_mode else None,
        )
        last: Exception | None = None
        for model in self.engine.llm_models:
            try:
                resp = self.engine.llm_client.models.generate_content(
                    model=model, contents=prompt, config=cfg
                )
                return resp.text or ""
            except errors.APIError as err:
                logger.warning(
                    "Agent LLM model %s failed (%s); falling back.", model, err
                )
                last = err
        raise last  # type: ignore[misc]

    def _sources(self) -> list[str]:
        return sorted({(m or {}).get("source", "unknown") for m in self.engine.all_metas})

    def _strip_filenames(self, query: str) -> str:
        """Remove any .pdf filenames from search sub-queries."""
        cleaned = query
        for src in self._sources():
            cleaned = re.sub(re.escape(src), " ", cleaned, flags=re.I)
        cleaned = re.sub(r"\b[\w\-.]+\.pdf\b", " ", cleaned, flags=re.I)
        return re.sub(r"\s+", " ", cleaned).strip(" ,;:-")

    def _trim_history(self, history: list[dict] | None) -> list[dict]:
        return [
            {"role": m["role"], "content": str(m["content"])[:600]}
            for m in (history or [])[-self.cfg.history_messages :]
        ]

    def _best(self, hits: list[dict]) -> float:
        return max((h["score"] for h in hits), default=float("-inf"))

    def _merge_context(self, state: AgentState) -> list[dict]:
        """Dedupe across sub-queries, drop low-confidence chunks, balance sources for comparisons."""
        thr = self.cfg.min_rerank_score
        best: dict[tuple, dict] = {}
        for q in state["sub_queries"]:
            for h in state["hits_by_query"].get(q, []):
                key = (h["source"], h["page"], hash(h["text"]))
                if key not in best or h["score"] > best[key]["score"]:
                    best[key] = h
        chunks = sorted(best.values(), key=lambda h: h["score"], reverse=True)
        strong = [h for h in chunks if h["score"] >= thr]
        chunks = strong or chunks

        k = self.cfg.final_k
        if state.get("intent") != "comparison":
            return chunks[:k]

        groups: dict[str, list[dict]] = {}
        for h in chunks:
            groups.setdefault(h["source"], []).append(h)
        picked: list[dict] = []
        while len(picked) < k and any(groups.values()):
            for src in list(groups):
                if groups[src] and len(picked) < k:
                    picked.append(groups[src].pop(0))
        return sorted(picked, key=lambda h: h["score"], reverse=True)

    @staticmethod
    def _verified_citations(answer: str, context: list[dict]) -> list[dict]:
        """Keep only (source, page) pairs that the answer cites AND that were retrieved."""
        seen, out = set(), []
        for h in context:
            key = (h["source"], h["page"])
            if key in seen:
                continue
            source_pat = re.escape(str(h["source"]))
            group_pat = (
                rf"{source_pat}\s*,\s*(?:pages?|pp?\.?)\s*"
                r"([0-9]+(?:\s*(?:,|&|\band\b)\s*[0-9]+)*)"
            )
            cited_pages: set[str] = set()
            for match in re.finditer(group_pat, answer or "", flags=re.I):
                cited_pages.update(re.findall(r"\d+", match.group(1)))
            if str(h["page"]) in cited_pages:
                seen.add(key)
                out.append(
                    {
                        "source": h["source"],
                        "page": h["page"],
                        "score": round(h["score"], 3),
                        "snippet": h["text"][:240],
                    }
                )
        return out

    # -------------------------------------------------------------------- nodes
    def _condense(self, state: AgentState) -> dict:
        q, history = state["question"], state.get("history") or []
        if not history:
            return {"standalone": q, "trace": [_step("condense", "No history; question used as-is.")]}

        convo = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in history)
        prompt = (
            "Rewrite the final user question as a standalone search question. Resolve pronouns and "
            'references ("it", "that method", "the second paper") using the conversation. Keep '
            "technical terms. If it is already standalone, return it unchanged. "
            "Output ONLY the question.\n\n"
            f"Conversation:\n{convo}\n\nFinal question: {q}\n\nStandalone question:"
        )
        try:
            lines = [l.strip().strip('"') for l in self._llm(prompt).splitlines() if l.strip()]
            out = lines[0] if lines else ""
        except Exception:
            out = ""
        if not out or len(out) > 500:
            out = q
        return {"standalone": out, "trace": [_step("condense", f"'{q}' -> '{out}'", original=q, standalone=out)]}

    def _plan(self, state: AgentState) -> dict:
        q = state["standalone"]
        n = self.cfg.max_sub_queries
        prompt = (
            "You are the planner of a PDF question-answering agent.\n"
            f"Available documents: {self._sources()}\n\n"
            "Classify the user question and produce search sub-queries.\n"
            '- intent "chitchat": greetings/thanks/meta questions about the assistant (no retrieval needed)\n'
            '- intent "comparison": compares or contrasts two or more documents/papers/methods\n'
            '- intent "single": everything else (DEFAULT whenever unsure; any factual question is "single")\n'
            f'For "comparison", give one self-contained sub-query per entity/document (max {n}). '
            'For "single", give exactly one keyword-rich sub-query.\n'
            "- NEVER include .pdf filenames inside sub_queries (filenames live in metadata, not chunk text, "
            "so including them hurts BM25, vector search, and reranking).\n"
            'Return JSON only: {"intent": "...", "sub_queries": ["..."]}\n\n'
            f"Question: {q}"
        )
        fallback_q = self._strip_filenames(q) or q
        intent, subs = "single", [fallback_q]
        try:
            data = _parse_json(self._llm(prompt, json_mode=True)) or {}
            cand_intent = str(data.get("intent", "single")).lower()
            raw_subs = [
                self._strip_filenames(s)
                for s in data.get("sub_queries", [])
                if isinstance(s, str) and s.strip()
            ]
            cand_subs = list(dict.fromkeys(s for s in raw_subs if s))[:n]
            if cand_intent in {"chitchat", "single", "comparison"}:
                intent = cand_intent
            if cand_subs:
                subs = cand_subs
        except Exception:
            pass
        if intent == "comparison" and len(subs) < 2:
            intent = "single"
        if intent == "single":
            subs = subs[:1]
        return {
            "intent": intent,
            "sub_queries": subs,
            "pending": subs,
            "rewrite_origins": {},
            "trace": [_step("plan", f"intent={intent}; {len(subs)} sub-quer{'y' if len(subs)==1 else 'ies'}", intent=intent, sub_queries=subs)],
        }

    def _retrieve(self, state: AgentState) -> dict:
        hits = dict(state.get("hits_by_query") or {})
        origins = dict(state.get("rewrite_origins") or {})
        sub_queries = list(state.get("sub_queries") or [])
        steps = []
        for q in state["pending"]:
            res = self.engine.retrieve(q, top_k=self.cfg.per_query_k, fetch_k=self.cfg.fetch_k)
            old_q = origins.get(q)
            if old_q and old_q in hits:
                old_best = self._best(hits[old_q])
                new_best = self._best(res)
                if old_best > new_best:
                    sub_queries = [old_q if sq == q else sq for sq in sub_queries]
                    steps.append(
                        _step(
                            "retrieve",
                            f"'{q}' scored {new_best:.3f} < original '{old_q}' ({old_best:.3f}); kept original",
                            query=old_q,
                            kept_original=True,
                        )
                    )
                    continue
                hits.pop(old_q, None)

            hits[q] = res
            top = res[0] if res else None
            steps.append(
                _step(
                    "retrieve",
                    f"'{q}' -> {len(res)} chunks"
                    + (f"; top {top['score']:.3f} ({top['source']}, p.{top['page']})" if top else ""),
                    query=q,
                    results=[{"source": r["source"], "page": r["page"], "score": round(r["score"], 3)} for r in res],
                )
            )
        sub_queries = list(dict.fromkeys(sub_queries))
        return {
            "sub_queries": sub_queries,
            "hits_by_query": hits,
            "pending": [],
            "rewrite_origins": {},
            "trace": steps,
        }

    def _grade(self, state: AgentState) -> dict:
        thr = self.cfg.min_rerank_score
        scores = {q: self._best(state["hits_by_query"].get(q, [])) for q in state["sub_queries"]}
        weak = [q for q, s in scores.items() if s < thr]
        return {
            "weak": weak,
            "trace": [
                _step(
                    "grade",
                    f"threshold={thr}; best scores={ {q: round(s, 3) for q, s in scores.items()} }; weak={len(weak)}",
                    scores={q: round(s, 3) for q, s in scores.items()},
                    weak=weak,
                )
            ],
        }

    def _route_after_grade(self, state: AgentState) -> str:
        weak, subs = state["weak"], state["sub_queries"]
        if not weak:
            return "generate"
        if state.get("attempt", 0) < self.cfg.max_retries:
            return "rewrite"
        return "abstain" if len(weak) == len(subs) else "generate"

    def _rewrite(self, state: AgentState) -> dict:
        weak, subs = state["weak"], state["sub_queries"]
        prompt = (
            "These search queries over technical PDFs returned low-confidence results. Rewrite each one "
            "to improve retrieval: use the terminology a paper would use, add synonyms/expansions of "
            "acronyms, drop filler words. Keep the original meaning; do not invent facts.\n"
            f"Queries: {json.dumps(weak)}\n"
            'Return JSON only: {"rewrites": ["...", ...]} (same order and length).'
        )
        rewrites: list[str] = []
        try:
            data = _parse_json(self._llm(prompt, json_mode=True)) or {}
            rewrites = [str(r).strip() for r in data.get("rewrites", [])]
        except Exception:
            pass
        mapping = {}
        for i, old in enumerate(weak):
            new = rewrites[i] if i < len(rewrites) and rewrites[i] else old
            mapping[old] = new

        hits = dict(state["hits_by_query"])
        new_subs = []
        origins: dict[str, str] = {}
        for q in subs:
            if q in mapping:
                new_q = mapping[q]
                if new_q.lower() != q.lower():
                    if new_q not in hits:
                        origins[new_q] = q
                    new_subs.append(new_q)
                else:
                    new_subs.append(q)
            else:
                new_subs.append(q)
        new_subs = list(dict.fromkeys(new_subs))
        pending = [q for q in new_subs if q not in hits]
        return {
            "sub_queries": new_subs,
            "pending": pending,
            "rewrite_origins": origins,
            "hits_by_query": hits,
            "attempt": state.get("attempt", 0) + 1,
            "trace": [_step("rewrite", f"retry {state.get('attempt', 0) + 1}: {mapping}", mapping=mapping)],
        }

    def _generate(self, state: AgentState) -> dict:
        context = self._merge_context(state)
        ranked = [
            (h["score"], h["text"], {"source": h["source"], "page": h["page"]}) for h in context
        ]
        q = state["standalone"]
        if state.get("intent") == "comparison":
            q += (
                "\n\nThis is a comparison question: organize the answer by document and state "
                "clearly when a document does not cover a point."
            )
        try:
            answer = self.engine.generate_answer(q, ranked) or ABSTAIN_MESSAGE
        except errors.APIError as err:
            answer = f"LLM error while generating the answer: {err}"
        citations = self._verified_citations(answer, context)
        abstained = is_abstention(answer)
        return {
            "context": context,
            "answer": answer,
            "citations": [] if abstained else citations,
            "abstained": abstained,
            "trace": [
                _step(
                    "generate",
                    f"{len(context)} chunks -> answer; {len(citations)} verified citation(s)"
                    + ("; LLM abstained" if abstained else ""),
                    sources=sorted({(h["source"], h["page"]) for h in context}),
                )
            ],
        }

    def _abstain(self, state: AgentState) -> dict:
        # Keep best near-miss chunks so the UI/eval can show what was retrieved.
        near = sorted(
            (h for q in state["sub_queries"] for h in state["hits_by_query"].get(q, [])),
            key=lambda h: h["score"],
            reverse=True,
        )[: self.cfg.final_k]
        return {
            "context": near,
            "answer": ABSTAIN_MESSAGE,
            "citations": [],
            "abstained": True,
            "trace": [_step("abstain", f"Low reranker confidence after {state.get('attempt', 0)} retr{'y' if state.get('attempt', 0)==1 else 'ies'}; abstaining.")],
        }

    def _chitchat(self, state: AgentState) -> dict:
        prompt = (
            "You are a PDF question-answering assistant that answers questions about uploaded PDFs "
            "with (file, page) citations and can compare documents. "
            f"Loaded documents: {self._sources()}.\n"
            "Reply to the user in at most 2 friendly sentences. Do NOT state facts about any document.\n\n"
            f"User: {state['question']}"
        )
        try:
            answer = self._llm(prompt).strip() or "Hi! Ask me anything about your uploaded PDFs."
        except Exception:
            answer = "Hi! Ask me anything about your uploaded PDFs."
        return {
            "context": [],
            "answer": answer,
            "citations": [],
            "abstained": False,
            "trace": [_step("chitchat", "No retrieval needed.")],
        }

    # -------------------------------------------------------------------- graph
    def _build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("condense", self._condense)
        g.add_node("plan", self._plan)
        g.add_node("retrieve", self._retrieve)
        g.add_node("grade", self._grade)
        g.add_node("rewrite", self._rewrite)
        g.add_node("generate", self._generate)
        g.add_node("abstain", self._abstain)
        g.add_node("chitchat", self._chitchat)

        g.add_edge(START, "condense")
        g.add_edge("condense", "plan")
        g.add_conditional_edges(
            "plan",
            lambda s: "chitchat" if s["intent"] == "chitchat" else "retrieve",
            {"chitchat": "chitchat", "retrieve": "retrieve"},
        )
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges(
            "grade",
            self._route_after_grade,
            {"generate": "generate", "rewrite": "rewrite", "abstain": "abstain"},
        )
        g.add_edge("rewrite", "retrieve")
        for node in ("generate", "abstain", "chitchat"):
            g.add_edge(node, END)
        return g.compile()

    # ---------------------------------------------------------------- public API
    def run(
        self,
        question: str,
        history: list[dict] | None = None,
        on_step: Callable[[dict], None] | None = None,
    ) -> dict:
        """Run the agent. `history` = prior [{"role","content"}] messages (excluding `question`).

        `on_step` is called with each trace entry as nodes finish (use for live st.status updates).
        Returns the final state plus `latency_s`.
        """
        state: dict = {
            "question": question,
            "history": self._trim_history(history),
            "attempt": 0,
            "hits_by_query": {},
            "context": [],
            "citations": [],
            "abstained": False,
            "trace": [],
        }
        t0 = time.time()
        for update in self.graph.stream(state, stream_mode="updates"):
            for _node, upd in update.items():
                if not upd:
                    continue
                for key, val in upd.items():
                    if key == "trace":
                        state["trace"] = state["trace"] + val
                        if on_step:
                            for s in val:
                                on_step(s)
                    else:
                        state[key] = val
        state["latency_s"] = round(time.time() - t0, 2)
        return state


if __name__ == "__main__":
    agent = RAGAgent(RAGEngine())
    chat: list[dict] = []
    while True:
        q = input("\nAsk (or 'exit'): ").strip()
        if q.lower() == "exit":
            break
        if not q:
            continue
        result = agent.run(q, chat, on_step=lambda s: print(f"  [{s['step']}] {s['detail']}"))
        print("\nAnswer:", result["answer"])
        for c in result["citations"]:
            print(f"  - ({c['source']}, Page {c['page']}) score={c['score']}")
        chat += [{"role": "user", "content": q}, {"role": "assistant", "content": result["answer"]}]
