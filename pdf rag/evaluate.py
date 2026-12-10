"""Full offline evaluation for PDF RAG:
- Part 1: Deterministic retrieval ablation (dense vs hybrid vs hybrid_rerank)
          and CrossEncoder threshold calibration (saved to eval_part1.json).
- Part 2: End-to-end RAGAgent + single-shot hybrid_rerank comparison with RAGAs
          (faithfulness, context_recall), saving results.json and eval_results.md.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import warnings
from pathlib import Path

from dotenv import load_dotenv
from google.genai import errors as genai_errors
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import context_recall, faithfulness

from agent import AgentConfig, RAGAgent, is_abstention
from rag_engine import RAGEngine

warnings.filterwarnings("ignore", category=DeprecationWarning)

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR.parent / ".env")
load_dotenv()

RESULTS_DIR = BASE_DIR / "results"
DATASET_PATH = BASE_DIR / "eval_dataset.json"
PART1_PATH = RESULTS_DIR / "eval_part1.json"
RESULTS_JSON_PATH = RESULTS_DIR / "results.json"
RESULTS_MD_PATH = RESULTS_DIR / "eval_results.md"
CHECKPOINT_PATH = RESULTS_DIR / "eval_checkpoint.json"

MODES = ("dense", "hybrid", "hybrid_rerank")
THRESHOLDS = (-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0)
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


def _next_available_path(path: Path) -> Path:
    """Return path if unused, otherwise append _1, _2, ... to avoid overwriting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return path
    idx = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{idx}{path.suffix}")
        if not candidate.exists():
            return candidate
        idx += 1


def _next_available_pair(path_a: Path, path_b: Path) -> tuple[Path, Path]:
    """Return a matching pair of unused paths (e.g. results_1.json & eval_results_1.md)."""
    path_a.parent.mkdir(parents=True, exist_ok=True)
    path_b.parent.mkdir(parents=True, exist_ok=True)
    if not path_a.exists() and not path_b.exists():
        return path_a, path_b
    idx = 1
    while True:
        cand_a = path_a.with_name(f"{path_a.stem}_{idx}{path_a.suffix}")
        cand_b = path_b.with_name(f"{path_b.stem}_{idx}{path_b.suffix}")
        if not cand_a.exists() and not cand_b.exists():
            return cand_a, cand_b
        idx += 1


def _latest_part1_path() -> Path | None:
    """Return the most recently modified eval_part1*.json in RESULTS_DIR, if any."""
    if not RESULTS_DIR.exists():
        return None
    candidates = sorted(
        RESULTS_DIR.glob("eval_part1*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _matches_gold(hit: dict, gold_item: dict, page_tol: int = 1) -> bool:
    if hit.get("source") != gold_item.get("source"):
        return False
    try:
        return abs(int(hit.get("page")) - int(gold_item.get("page"))) <= page_tol
    except (TypeError, ValueError):
        return False


def recall_at_k(hits: list[dict], gold: list[dict], k: int, page_tol: int = 1) -> float:
    if not gold:
        return 0.0
    top = hits[:k]
    matched = sum(
        1 for g in gold if any(_matches_gold(h, g, page_tol=page_tol) for h in top)
    )
    return matched / len(gold)


def mrr_at_k(hits: list[dict], gold: list[dict], k: int = 5, page_tol: int = 1) -> float:
    for rank, h in enumerate(hits[:k], start=1):
        if any(_matches_gold(h, g, page_tol=page_tol) for g in gold):
            return 1.0 / rank
    return 0.0


def _score_summary(scores: list[float]) -> dict[str, float]:
    return {
        "count": len(scores),
        "min": round(min(scores), 4),
        "median": round(statistics.median(scores), 4),
        "max": round(max(scores), 4),
    }


def _is_daily_quota_error(err: Exception | str) -> bool:
    msg = str(err).lower()
    if any(
        tok in msg
        for tok in (
            "requestsperday",
            "per day",
            "tokens per day",
            "tpd",
            "daily limit",
        )
    ):
        return True
    return "429" in msg and ("day" in msg or "daily" in msg)


def _is_rate_limit_error(err: Exception | str) -> bool:
    msg = str(err).lower()
    return any(
        tok in msg
        for tok in ("429", "rate limit", "rate_limit", "resource_exhausted", "tpm", "rpm")
    )


def _is_transient_error(err: Exception | str) -> bool:
    msg = str(err).lower()
    return _is_rate_limit_error(msg) or any(
        tok in msg for tok in ("503", "504", "unavailable", "deadline_exceeded", "timeout")
    )


def _prune_daily_exhausted_models(engine: RAGEngine, err: Exception | str) -> bool:
    """Drop exhausted non-primary models so a fallback's RPD error does not mask a live primary."""
    if len(engine.llm_models) <= 1:
        return False
    msg = str(err).lower()
    primary = engine.llm_models[0]
    if primary.lower() in msg and _is_daily_quota_error(msg):
        return False
    engine.llm_models = (primary,)
    print(f"  Pruned daily-exhausted fallback models; continuing with {primary}.", flush=True)
    return True


def _load_checkpoint(fresh: bool = False) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if fresh and CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()
    if CHECKPOINT_PATH.exists():
        data = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
        for key, default in (("hr", {}), ("agent", {}), ("ragas_hr", []), ("ragas_agent", [])):
            data.setdefault(key, default)
        return data
    return {"hr": {}, "agent": {}, "ragas_hr": [], "ragas_agent": []}


def _save_checkpoint(ckpt: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_PATH.write_text(json.dumps(ckpt, indent=2), encoding="utf-8")


def _checkpoint_counts(ckpt: dict, total: int, answerable_n: int) -> str:
    return (
        f"hr={len(ckpt.get('hr', {}))}/{total}, "
        f"agent={len(ckpt.get('agent', {}))}/{total}, "
        f"ragas_hr={len(ckpt.get('ragas_hr', []))}/{answerable_n}, "
        f"ragas_agent={len(ckpt.get('ragas_agent', []))}/{answerable_n}"
    )


def run_part1(engine: RAGEngine, dataset: list[dict]) -> dict:
    answerable = [c for c in dataset if c["type"] != "trap"]
    traps = [c for c in dataset if c["type"] == "trap"]

    retrieval_metrics: dict[str, dict[str, float]] = {}
    per_mode_details: dict[str, list[dict]] = {}

    for mode in MODES:
        r1s, r3s, r5s, mrrs = [], [], [], []
        details = []
        for case in answerable:
            hits = engine.retrieve(case["question"], top_k=5, fetch_k=15, mode=mode)
            r1 = recall_at_k(hits, case["gold"], 1)
            r3 = recall_at_k(hits, case["gold"], 3)
            r5 = recall_at_k(hits, case["gold"], 5)
            mrr = mrr_at_k(hits, case["gold"], 5)
            r1s.append(r1)
            r3s.append(r3)
            r5s.append(r5)
            mrrs.append(mrr)
            details.append(
                {
                    "id": case["id"],
                    "type": case["type"],
                    "recall_1": round(r1, 4),
                    "recall_3": round(r3, 4),
                    "recall_5": round(r5, 4),
                    "mrr": round(mrr, 4),
                    "top_hits": [
                        {
                            "source": h["source"],
                            "page": h["page"],
                            "score": round(h["score"], 4),
                        }
                        for h in hits
                    ],
                }
            )

        retrieval_metrics[mode] = {
            "recall_1": round(statistics.mean(r1s), 4),
            "recall_3": round(statistics.mean(r3s), 4),
            "recall_5": round(statistics.mean(r5s), 4),
            "mrr": round(statistics.mean(mrrs), 4),
        }
        per_mode_details[mode] = details

    print(f"\n=== Retrieval Ablation (Answerable Questions, n={len(answerable)}) ===")
    print(f"{'Mode':<16} {'Recall@1':>10} {'Recall@3':>10} {'Recall@5':>10} {'MRR':>10}")
    print("-" * 60)
    for mode in MODES:
        m = retrieval_metrics[mode]
        print(
            f"{mode:<16} {m['recall_1']:>10.3f} {m['recall_3']:>10.3f} "
            f"{m['recall_5']:>10.3f} {m['mrr']:>10.3f}"
        )

    ans_scores = [
        d["top_hits"][0]["score"] if d["top_hits"] else float("-inf")
        for d in per_mode_details["hybrid_rerank"]
    ]

    trap_details = []
    trap_scores: list[float] = []
    for case in traps:
        hits = engine.retrieve(case["question"], top_k=5, fetch_k=15, mode="hybrid_rerank")
        top_score = hits[0]["score"] if hits else float("-inf")
        trap_scores.append(top_score)
        trap_details.append(
            {
                "id": case["id"],
                "question": case["question"],
                "top_score": round(top_score, 4),
                "top_hit": (
                    {"source": hits[0]["source"], "page": hits[0]["page"]}
                    if hits
                    else None
                ),
            }
        )

    ans_summary = _score_summary(ans_scores)
    trap_summary = _score_summary(trap_scores)

    print("\n=== CrossEncoder Top-1 Score Summary (hybrid_rerank) ===")
    print(
        f"Answerable (n={ans_summary['count']}): min={ans_summary['min']:.3f}, "
        f"median={ans_summary['median']:.3f}, max={ans_summary['max']:.3f}"
    )
    print(
        f"Trap       (n={trap_summary['count']}): min={trap_summary['min']:.3f}, "
        f"median={trap_summary['median']:.3f}, max={trap_summary['max']:.3f}"
    )
    for td in trap_details:
        hit = td["top_hit"]
        hit_str = f"{hit['source']} p.{hit['page']}" if hit else "none"
        print(f"  - {td['id']}: score={td['top_score']:.3f} ({hit_str}) | {td['question'][:60]}")

    sweep_table: list[dict] = []
    print("\n=== Threshold Sweep (AgentConfig.min_rerank_score) ===")
    print(f"{'Threshold':>10} {'Answerable Pass':>18} {'Trap Abstain':>16}")
    print("-" * 48)
    for thr in THRESHOLDS:
        ans_pass = sum(1 for s in ans_scores if s >= thr) / len(ans_scores)
        trap_abstain = sum(1 for s in trap_scores if s < thr) / len(trap_scores)
        row = {
            "threshold": thr,
            "answerable_pass_rate": round(ans_pass, 4),
            "trap_abstention_rate": round(trap_abstain, 4),
        }
        sweep_table.append(row)
        print(f"{thr:>10.1f} {ans_pass:>17.1%} {trap_abstain:>15.1%}")

    payload = {
        "dataset_counts": {
            "total": len(dataset),
            "answerable": len(answerable),
            "trap": len(traps),
        },
        "retrieval_metrics": retrieval_metrics,
        "score_summary": {"answerable": ans_summary, "trap": trap_summary},
        "threshold_sweep": sweep_table,
        "trap_details": trap_details,
        "per_mode_details": per_mode_details,
    }
    part1_out = _next_available_path(PART1_PATH)
    part1_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Part 1 evaluation report to {part1_out}")
    return payload


def _default_gemini_judge(engine: RAGEngine | None = None) -> str:
    """Prefer the strongest non-lite Gemini model configured on RAGEngine."""
    models = engine.llm_models if engine is not None else (
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.6-flash",
    )
    for m in models:
        if "lite" not in m.lower():
            return m
    return models[0] if models else "gemini-3.5-flash"


def _build_ragas_judge(
    judge_provider: str,
    judge_model: str,
) -> tuple[LangchainLLMWrapper, LangchainEmbeddingsWrapper]:
    if judge_provider == "groq":
        chat_model = ChatGroq(
            model=judge_model,
            temperature=0.0,
            reasoning_effort="low",
            max_retries=1,
        )
    elif judge_provider == "gemini":
        chat_model = ChatGoogleGenerativeAI(
            model=judge_model,
            temperature=0.0,
            max_retries=1,
        )
    else:
        raise ValueError(f"Unsupported judge_provider: {judge_provider!r}")

    llm = LangchainLLMWrapper(chat_model)
    emb = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    )
    return llm, emb


def _run_ragas_batched(
    rows: list[dict],
    judge_provider: str,
    judge_model: str,
    judge_emb: LangchainEmbeddingsWrapper,
    batch_size: int = 1,
    sleep_s: float = 15.0,
    ckpt: dict | None = None,
    ckpt_key: str | None = None,
    total_cases: int = 30,
) -> tuple[float, float, list[dict]]:
    """Run RAGAs faithfulness & context_recall with backoff, daily-cap exit & checkpointing."""
    raw_records: list[dict] = (
        list(ckpt.get(ckpt_key, [])) if (ckpt is not None and ckpt_key) else []
    )
    all_records: list[dict] = []
    for rec in raw_records:
        if rec.get("faithfulness") is None or rec.get("context_recall") is None:
            break
        all_records.append(rec)
    if ckpt is not None and ckpt_key and len(all_records) != len(raw_records):
        ckpt[ckpt_key] = all_records
        _save_checkpoint(ckpt)
    start_offset = len(all_records)
    if start_offset:
        print(f"    Resuming {ckpt_key} from row {start_offset}/{len(rows)}", flush=True)

    run_cfg = RunConfig(max_workers=1, max_retries=1, max_wait=15, timeout=60)
    judge_llm, _ = _build_ragas_judge(judge_provider, judge_model)

    for start in range(start_offset, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        ds = EvaluationDataset.from_list(batch)
        batch_records: list[dict] | None = None

        for attempt in range(3):
            try:
                res = evaluate(
                    dataset=ds,
                    metrics=[faithfulness, context_recall],
                    llm=judge_llm,
                    embeddings=judge_emb,
                    run_config=run_cfg,
                    show_progress=False,
                )
                df = res.to_pandas()
                parsed: list[dict] = []
                has_nan = False
                for rec in df.to_dict(orient="records"):
                    f_val = rec.get("faithfulness")
                    c_val = rec.get("context_recall")
                    f_clean = (
                        None
                        if f_val is None or (isinstance(f_val, float) and math.isnan(f_val))
                        else round(float(f_val), 4)
                    )
                    c_clean = (
                        None
                        if c_val is None or (isinstance(c_val, float) and math.isnan(c_val))
                        else round(float(c_val), 4)
                    )
                    if f_clean is None or c_clean is None:
                        has_nan = True
                    parsed.append(
                        {
                            "user_input": rec.get("user_input", ""),
                            "faithfulness": f_clean,
                            "context_recall": c_clean,
                        }
                    )
                if has_nan:
                    if attempt < 2:
                        wait_s = 25.0
                        print(
                            f"    [{ckpt_key}] row {start + 1}/{len(rows)} returned NaN; backing off {wait_s:.0f}s...",
                            flush=True,
                        )
                        time.sleep(wait_s)
                        continue
                    if ckpt is not None:
                        _save_checkpoint(ckpt)
                        counts = _checkpoint_counts(ckpt, total_cases, len(rows))
                    else:
                        counts = f"{ckpt_key}={len(all_records)}/{len(rows)}"
                    print(
                        f"\n[STOPPED] RAGAs returned NaN after retries on {judge_provider} ({judge_model}) "
                        f"(likely daily TPD/rate-limit exhaustion).\n"
                        f"Saved checkpoint to {CHECKPOINT_PATH} ({counts}).",
                        flush=True,
                    )
                    raise SystemExit(1)
                batch_records = parsed
                break
            except Exception as err:
                if _is_daily_quota_error(err):
                    if ckpt is not None:
                        _save_checkpoint(ckpt)
                        counts = _checkpoint_counts(ckpt, total_cases, len(rows))
                    else:
                        counts = f"{ckpt_key}={len(all_records)}/{len(rows)}"
                    print(
                        f"\n[STOPPED] Daily quota exhausted on {judge_provider} ({judge_model}): {err}\n"
                        f"Saved checkpoint to {CHECKPOINT_PATH} ({counts}).",
                        flush=True,
                    )
                    raise SystemExit(1)

                wait_s = 25.0 if _is_rate_limit_error(err) else max(15.0, sleep_s)
                if attempt < 2:
                    print(
                        f"    [{ckpt_key}] row {start + 1}/{len(rows)} hit error ({err}); waiting {wait_s:.0f}s before retry {attempt + 2}/3...",
                        flush=True,
                    )
                    time.sleep(wait_s)
                else:
                    if ckpt is not None:
                        _save_checkpoint(ckpt)
                        counts = _checkpoint_counts(ckpt, total_cases, len(rows))
                    else:
                        counts = f"{ckpt_key}={len(all_records)}/{len(rows)}"
                    print(
                        f"\n[STOPPED] RAGAs judge failed after retries ({err}).\n"
                        f"Saved checkpoint to {CHECKPOINT_PATH} ({counts}).",
                        flush=True,
                    )
                    raise SystemExit(1)

        assert batch_records is not None
        all_records.extend(batch_records)
        if ckpt is not None and ckpt_key:
            ckpt[ckpt_key] = all_records
            _save_checkpoint(ckpt)
        last_rec = batch_records[-1]
        print(
            f"    [{ckpt_key}] {len(all_records)}/{len(rows)} "
            f"faith={last_rec['faithfulness']} recall={last_rec['context_recall']}",
            flush=True,
        )
        if start + batch_size < len(rows):
            time.sleep(sleep_s)

    faith_vals = [r["faithfulness"] for r in all_records if r["faithfulness"] is not None]
    recall_vals = [r["context_recall"] for r in all_records if r["context_recall"] is not None]
    mean_faith = round(statistics.mean(faith_vals), 4) if faith_vals else 0.0
    mean_recall = round(statistics.mean(recall_vals), 4) if recall_vals else 0.0
    return mean_faith, mean_recall, all_records


def _fmt_metric(val: float | None, is_pct: bool = False) -> str:
    if val is None:
        return "—"
    return f"{val:.1%}" if is_pct else f"{val:.3f}"


def _run_generation_phase(
    engine: RAGEngine,
    dataset: list[dict],
    ckpt: dict,
    sleep_s: float = 4.0,
) -> tuple[list[dict], list[dict], float, list[dict], list[dict], float, float, float]:
    answerable = [c for c in dataset if c["type"] != "trap"]
    traps = [c for c in dataset if c["type"] == "trap"]

    # 1. Single-shot Hybrid + Rerank generation baseline
    print(f"\n=== Running Hybrid + Rerank Baseline (n={len(dataset)}) ===", flush=True)
    hr_ragas_rows: list[dict] = []
    hr_details: list[dict] = []
    hr_trap_abstained = 0

    for idx, case in enumerate(dataset, start=1):
        cid = case["id"]
        if cid in ckpt["hr"]:
            entry = ckpt["hr"][cid]
            detail = entry["detail"]
            abstained = detail["abstained"]
            if case["type"] == "trap":
                if abstained:
                    hr_trap_abstained += 1
            elif entry.get("ragas_row"):
                hr_ragas_rows.append(entry["ragas_row"])
            hr_details.append(detail)
            print(f"  [{idx}/{len(dataset)}] {cid} ({case['type']}) [cached] abstained={abstained}", flush=True)
            continue

        hits = engine.retrieve(case["question"], top_k=5, fetch_k=15, mode="hybrid_rerank")
        ranked = [
            (h["score"], h["text"], {"source": h["source"], "page": h["page"]})
            for h in hits
        ]

        answer: str | None = None
        for attempt in range(3):
            try:
                answer = engine.generate_answer(case["question"], ranked)
                break
            except genai_errors.APIError as err:
                if _is_daily_quota_error(err):
                    if _prune_daily_exhausted_models(engine, err) and attempt < 2:
                        time.sleep(15.0)
                        continue
                    _save_checkpoint(ckpt)
                    print(
                        f"\n[STOPPED] Gemini daily quota exhausted during baseline {cid}: {err}\n"
                        f"Saved checkpoint ({_checkpoint_counts(ckpt, len(dataset), len(answerable))}).",
                        flush=True,
                    )
                    raise SystemExit(1)
                if attempt < 2 and _is_transient_error(err):
                    wait_s = 25.0 if _is_rate_limit_error(err) else 15.0
                    print(f"  [{cid}] transient API error; waiting {wait_s:.0f}s before retry {attempt + 2}/3...", flush=True)
                    time.sleep(wait_s)
                    continue
                _save_checkpoint(ckpt)
                print(
                    f"\n[STOPPED] Gemini API failed during baseline {cid}: {err}\n"
                    f"Saved checkpoint ({_checkpoint_counts(ckpt, len(dataset), len(answerable))}).",
                    flush=True,
                )
                raise SystemExit(1)

        assert answer is not None
        abstained = is_abstention(answer)
        ragas_row = None
        if case["type"] == "trap":
            if abstained:
                hr_trap_abstained += 1
        else:
            ragas_row = {
                "user_input": case["question"],
                "retrieved_contexts": [h["text"] for h in hits],
                "response": answer,
                "reference": case["reference_answer"],
            }
            hr_ragas_rows.append(ragas_row)
        detail = {
            "id": cid,
            "type": case["type"],
            "abstained": abstained,
            "answer": answer,
            "top_hit": (
                {"source": hits[0]["source"], "page": hits[0]["page"], "score": round(hits[0]["score"], 4)}
                if hits
                else None
            ),
        }
        hr_details.append(detail)
        ckpt["hr"][cid] = {"detail": detail, "ragas_row": ragas_row}
        _save_checkpoint(ckpt)
        print(f"  [{idx}/{len(dataset)}] {cid} ({case['type']}) abstained={abstained}", flush=True)
        time.sleep(sleep_s)

    hr_trap_rate = round(hr_trap_abstained / len(traps), 4) if traps else 0.0

    # 2. Full LangGraph Agent
    print(f"\n=== Running Full LangGraph Agent (min_rerank_score={AgentConfig().min_rerank_score}, n={len(dataset)}) ===", flush=True)
    agent = RAGAgent(engine, AgentConfig())
    agent_ragas_rows: list[dict] = []
    agent_details: list[dict] = []
    agent_r5s: list[float] = []
    agent_mrrs: list[float] = []
    agent_trap_abstained = 0

    for idx, case in enumerate(dataset, start=1):
        cid = case["id"]
        if cid in ckpt["agent"]:
            entry = ckpt["agent"][cid]
            detail = entry["detail"]
            abstained = detail["abstained"]
            if case["type"] == "trap":
                if abstained:
                    agent_trap_abstained += 1
            else:
                agent_r5s.append(entry["r5"])
                agent_mrrs.append(entry["mrr"])
                if entry.get("ragas_row"):
                    agent_ragas_rows.append(entry["ragas_row"])
            agent_details.append(detail)
            print(f"  [{idx}/{len(dataset)}] {cid} ({case['type']}) [cached] abstained={abstained}", flush=True)
            continue

        res: dict | None = None
        for attempt in range(3):
            try:
                candidate = agent.run(case["question"], history=case.get("history", []))
            except genai_errors.APIError as err:
                if _is_daily_quota_error(err):
                    if _prune_daily_exhausted_models(engine, err) and attempt < 2:
                        time.sleep(15.0)
                        continue
                    _save_checkpoint(ckpt)
                    print(
                        f"\n[STOPPED] Gemini daily quota exhausted during agent {cid}: {err}\n"
                        f"Saved checkpoint ({_checkpoint_counts(ckpt, len(dataset), len(answerable))}).",
                        flush=True,
                    )
                    raise SystemExit(1)
                if attempt < 2 and _is_transient_error(err):
                    wait_s = 25.0 if _is_rate_limit_error(err) else 15.0
                    print(f"  [{cid}] agent transient error; waiting {wait_s:.0f}s before retry {attempt + 2}/3...", flush=True)
                    time.sleep(wait_s)
                    continue
                _save_checkpoint(ckpt)
                print(
                    f"\n[STOPPED] Gemini API failed during agent {cid}: {err}\n"
                    f"Saved checkpoint ({_checkpoint_counts(ckpt, len(dataset), len(answerable))}).",
                    flush=True,
                )
                raise SystemExit(1)

            ans_text = candidate.get("answer", "")
            if ans_text.startswith("LLM error while generating the answer:"):
                if _is_daily_quota_error(ans_text):
                    if _prune_daily_exhausted_models(engine, ans_text) and attempt < 2:
                        time.sleep(15.0)
                        continue
                    _save_checkpoint(ckpt)
                    print(
                        f"\n[STOPPED] Gemini daily quota exhausted during agent {cid}: {ans_text}\n"
                        f"Saved checkpoint ({_checkpoint_counts(ckpt, len(dataset), len(answerable))}).",
                        flush=True,
                    )
                    raise SystemExit(1)
                if attempt < 2 and _is_transient_error(ans_text):
                    wait_s = 25.0 if _is_rate_limit_error(ans_text) else 15.0
                    print(f"  [{cid}] agent generation retry in {wait_s:.0f}s ({attempt + 2}/3)...", flush=True)
                    time.sleep(wait_s)
                    continue
                _save_checkpoint(ckpt)
                print(
                    f"\n[STOPPED] Agent generation error on {cid}: {ans_text}\n"
                    f"Saved checkpoint ({_checkpoint_counts(ckpt, len(dataset), len(answerable))}).",
                    flush=True,
                )
                raise SystemExit(1)
            res = candidate
            break

        assert res is not None
        ctx = res.get("context", [])
        abstained = bool(res.get("abstained", False))
        ragas_row = None
        r5, mrr = 0.0, 0.0

        if case["type"] == "trap":
            if abstained:
                agent_trap_abstained += 1
        else:
            r5 = recall_at_k(ctx, case["gold"], 5)
            mrr = mrr_at_k(ctx, case["gold"], 5)
            agent_r5s.append(r5)
            agent_mrrs.append(mrr)
            ragas_row = {
                "user_input": res.get("standalone") or case["question"],
                "retrieved_contexts": [h["text"] for h in ctx],
                "response": res.get("answer", ""),
                "reference": case["reference_answer"],
            }
            agent_ragas_rows.append(ragas_row)

        detail = {
            "id": cid,
            "type": case["type"],
            "standalone": res.get("standalone"),
            "intent": res.get("intent"),
            "sub_queries": res.get("sub_queries"),
            "abstained": abstained,
            "citations": res.get("citations", []),
            "latency_s": res.get("latency_s"),
            "answer": res.get("answer", ""),
            "trace": [
                {"step": t["step"], "detail": t["detail"]}
                for t in res.get("trace", [])
            ],
        }
        agent_details.append(detail)
        ckpt["agent"][cid] = {"detail": detail, "ragas_row": ragas_row, "r5": r5, "mrr": mrr}
        _save_checkpoint(ckpt)
        print(
            f"  [{idx}/{len(dataset)}] {cid} ({case['type']}) "
            f"intent={res.get('intent')} abstained={abstained} latency={res.get('latency_s')}s",
            flush=True,
        )
        time.sleep(sleep_s)

    agent_r5 = round(statistics.mean(agent_r5s), 4) if agent_r5s else 0.0
    agent_mrr = round(statistics.mean(agent_mrrs), 4) if agent_mrrs else 0.0
    agent_trap_rate = round(agent_trap_abstained / len(traps), 4) if traps else 0.0
    return (
        hr_ragas_rows,
        hr_details,
        hr_trap_rate,
        agent_ragas_rows,
        agent_details,
        agent_r5,
        agent_mrr,
        agent_trap_rate,
    )


def _load_generation_from_checkpoint(
    dataset: list[dict], ckpt: dict
) -> tuple[list[dict], list[dict], float, list[dict], list[dict], float, float, float]:
    """Reconstruct generation outputs from eval_checkpoint.json with zero Gemini calls."""
    missing_hr = [c["id"] for c in dataset if c["id"] not in ckpt.get("hr", {})]
    missing_ag = [c["id"] for c in dataset if c["id"] not in ckpt.get("agent", {})]
    if missing_hr or missing_ag:
        raise SystemExit(
            f"Checkpoint incomplete for --only-ragas: missing hr={missing_hr}, agent={missing_ag}. "
            "Run --part2 --only-gen first."
        )

    traps = [c for c in dataset if c["type"] == "trap"]
    hr_ragas_rows, hr_details = [], []
    hr_trap_abstained = 0
    agent_ragas_rows, agent_details = [], []
    agent_r5s, agent_mrrs = [], []
    agent_trap_abstained = 0

    for case in dataset:
        cid = case["id"]
        hr_entry = ckpt["hr"][cid]
        hr_details.append(hr_entry["detail"])
        if case["type"] == "trap":
            if hr_entry["detail"]["abstained"]:
                hr_trap_abstained += 1
        elif hr_entry.get("ragas_row"):
            hr_ragas_rows.append(hr_entry["ragas_row"])

        ag_entry = ckpt["agent"][cid]
        agent_details.append(ag_entry["detail"])
        if case["type"] == "trap":
            if ag_entry["detail"]["abstained"]:
                agent_trap_abstained += 1
        else:
            agent_r5s.append(ag_entry["r5"])
            agent_mrrs.append(ag_entry["mrr"])
            if ag_entry.get("ragas_row"):
                agent_ragas_rows.append(ag_entry["ragas_row"])

    hr_trap_rate = round(hr_trap_abstained / len(traps), 4) if traps else 0.0
    agent_r5 = round(statistics.mean(agent_r5s), 4) if agent_r5s else 0.0
    agent_mrr = round(statistics.mean(agent_mrrs), 4) if agent_mrrs else 0.0
    agent_trap_rate = round(agent_trap_abstained / len(traps), 4) if traps else 0.0
    return (
        hr_ragas_rows,
        hr_details,
        hr_trap_rate,
        agent_ragas_rows,
        agent_details,
        agent_r5,
        agent_mrr,
        agent_trap_rate,
    )


def run_part2(
    engine: RAGEngine | None,
    dataset: list[dict],
    part1: dict,
    judge_provider: str = "groq",
    judge_model: str | None = None,
    ragas_batch_size: int = 1,
    ragas_sleep: float = 15.0,
    gen_sleep: float = 4.0,
    only_gen: bool = False,
    only_ragas: bool = False,
    fresh: bool = False,
) -> dict | None:
    ckpt = _load_checkpoint(fresh=fresh)

    if only_ragas:
        (
            hr_ragas_rows,
            hr_details,
            hr_trap_rate,
            agent_ragas_rows,
            agent_details,
            agent_r5,
            agent_mrr,
            agent_trap_rate,
        ) = _load_generation_from_checkpoint(dataset, ckpt)
    else:
        assert engine is not None
        (
            hr_ragas_rows,
            hr_details,
            hr_trap_rate,
            agent_ragas_rows,
            agent_details,
            agent_r5,
            agent_mrr,
            agent_trap_rate,
        ) = _run_generation_phase(engine, dataset, ckpt, sleep_s=gen_sleep)

    if only_gen:
        answerable_n = sum(1 for c in dataset if c["type"] != "trap")
        print(
            f"\n--only-gen complete! Saved checkpoint to {CHECKPOINT_PATH} "
            f"({_checkpoint_counts(ckpt, len(dataset), answerable_n)}).",
            flush=True,
        )
        return None

    resolved_judge = judge_model or (
        DEFAULT_GROQ_MODEL if judge_provider == "groq" else _default_gemini_judge(engine)
    )
    print(
        f"\n=== Scoring Faithfulness & Context Recall with RAGAs "
        f"(provider={judge_provider}, model={resolved_judge}, batch={ragas_batch_size}, sleep={ragas_sleep}s) ===",
        flush=True,
    )
    _, judge_emb = _build_ragas_judge(judge_provider, resolved_judge)

    print(f"  Evaluating Hybrid + Rerank (n={len(hr_ragas_rows)})...", flush=True)
    hr_faith, hr_ctx_recall, hr_ragas_records = _run_ragas_batched(
        hr_ragas_rows,
        judge_provider,
        resolved_judge,
        judge_emb,
        batch_size=ragas_batch_size,
        sleep_s=ragas_sleep,
        ckpt=ckpt,
        ckpt_key="ragas_hr",
        total_cases=len(dataset),
    )
    time.sleep(ragas_sleep)

    print(f"  Evaluating Full LangGraph Agent (n={len(agent_ragas_rows)})...", flush=True)
    agent_faith, agent_ctx_recall, agent_ragas_records = _run_ragas_batched(
        agent_ragas_rows,
        judge_provider,
        resolved_judge,
        judge_emb,
        batch_size=ragas_batch_size,
        sleep_s=ragas_sleep,
        ckpt=ckpt,
        ckpt_key="ragas_agent",
        total_cases=len(dataset),
    )

    p1_metrics = part1["retrieval_metrics"]
    ablation_table = [
        {
            "system": "Dense Only",
            "recall_5": p1_metrics["dense"]["recall_5"],
            "mrr": p1_metrics["dense"]["mrr"],
            "trap_abstention": None,
            "faithfulness": None,
            "context_recall": None,
        },
        {
            "system": "Hybrid (BM25 + RRF)",
            "recall_5": p1_metrics["hybrid"]["recall_5"],
            "mrr": p1_metrics["hybrid"]["mrr"],
            "trap_abstention": None,
            "faithfulness": None,
            "context_recall": None,
        },
        {
            "system": "Hybrid + Rerank",
            "recall_5": p1_metrics["hybrid_rerank"]["recall_5"],
            "mrr": p1_metrics["hybrid_rerank"]["mrr"],
            "trap_abstention": hr_trap_rate,
            "faithfulness": hr_faith,
            "context_recall": hr_ctx_recall,
        },
        {
            "system": "Full LangGraph Agent",
            "recall_5": agent_r5,
            "mrr": agent_mrr,
            "trap_abstention": agent_trap_rate,
            "faithfulness": agent_faith,
            "context_recall": agent_ctx_recall,
        },
    ]

    print("\n=== Final 4-Row Ablation Table ===")
    header = (
        f"{'System':<24} {'Recall@5':>9} {'MRR':>8} "
        f"{'Trap Abstain':>14} {'Faithfulness':>14} {'Context Recall':>16}"
    )
    print(header)
    print("-" * len(header))
    for row in ablation_table:
        print(
            f"{row['system']:<24} "
            f"{_fmt_metric(row['recall_5']):>9} "
            f"{_fmt_metric(row['mrr']):>8} "
            f"{_fmt_metric(row['trap_abstention'], is_pct=True):>14} "
            f"{_fmt_metric(row['faithfulness']):>14} "
            f"{_fmt_metric(row['context_recall']):>16}"
        )

    config_block: dict = {
        "dataset_counts": part1["dataset_counts"],
        "min_rerank_score": AgentConfig().min_rerank_score,
        "judge_provider": judge_provider,
        "judge_model": resolved_judge,
        "ragas_batch_size": ragas_batch_size,
        "ragas_sleep": ragas_sleep,
    }
    if judge_provider == "groq":
        config_block["reasoning_effort"] = "low"

    results_payload = {
        "config": config_block,
        "ablation_table": ablation_table,
        "part1_summary": {
            "score_summary": part1["score_summary"],
            "threshold_sweep": part1["threshold_sweep"],
        },
        "ragas_per_case": {
            "hybrid_rerank": hr_ragas_records,
            "full_agent": agent_ragas_records,
        },
        "case_details": {
            "hybrid_rerank": hr_details,
            "full_agent": agent_details,
        },
    }
    results_json_out, results_md_out = _next_available_pair(RESULTS_JSON_PATH, RESULTS_MD_PATH)
    results_json_out.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    judge_note = (
        f"`{resolved_judge}` via Groq (`reasoning_effort=\"low\"`)"
        if judge_provider == "groq"
        else f"`{resolved_judge}` via Gemini"
    )
    md_lines = [
        "# PDF RAG Evaluation Results",
        "",
        f"- **Dataset:** {part1['dataset_counts']['total']} cases "
        f"({part1['dataset_counts']['answerable']} answerable, {part1['dataset_counts']['trap']} traps)",
        f"- **Calibrated `AgentConfig.min_rerank_score`:** `{AgentConfig().min_rerank_score}`",
        f"- **RAGAs Judge LLM:** {judge_note} + `all-MiniLM-L6-v2`",
        "",
        "## Ablation Table",
        "",
        "| System | Recall@5 | MRR | Trap Abstention | Faithfulness | Context Recall |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in ablation_table:
        md_lines.append(
            f"| {row['system']} "
            f"| {_fmt_metric(row['recall_5'])} "
            f"| {_fmt_metric(row['mrr'])} "
            f"| {_fmt_metric(row['trap_abstention'], is_pct=True)} "
            f"| {_fmt_metric(row['faithfulness'])} "
            f"| {_fmt_metric(row['context_recall'])} |"
        )
    md_lines.extend(
        [
            "",
            "## CrossEncoder Calibration Summary",
            "",
            f"- **Answerable top-1 score:** min `{part1['score_summary']['answerable']['min']:.3f}`, "
            f"median `{part1['score_summary']['answerable']['median']:.3f}`, "
            f"max `{part1['score_summary']['answerable']['max']:.3f}`",
            f"- **Trap top-1 score:** min `{part1['score_summary']['trap']['min']:.3f}`, "
            f"median `{part1['score_summary']['trap']['median']:.3f}`, "
            f"max `{part1['score_summary']['trap']['max']:.3f}`",
            "",
        ]
    )
    results_md_out.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"\nSaved {results_json_out} and {results_md_out}")
    return results_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PDF RAG pipeline (Part 1 + Part 2).")
    parser.add_argument("--part1", action="store_true", help="Run Part 1 retrieval ablation only.")
    parser.add_argument(
        "--part2",
        action="store_true",
        help="Run Part 2 agent + RAGAs evaluation using existing eval_part1.json.",
    )
    parser.add_argument(
        "--judge-provider",
        choices=["groq", "gemini"],
        default="groq",
        help="LLM provider for RAGAs judge (default: groq).",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Judge model ID (defaults to openai/gpt-oss-120b for groq, or strongest non-lite Gemini model).",
    )
    parser.add_argument(
        "--ragas-batch-size",
        type=int,
        default=1,
        help="Rows per RAGAs batch (default: 1 to respect Groq 8,000 TPM limit).",
    )
    parser.add_argument(
        "--ragas-sleep",
        type=float,
        default=15.0,
        help="Seconds to sleep between RAGAs batches (default: 15.0).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=4.0,
        help="Seconds to sleep between Gemini generation cases (default: 4.0).",
    )
    parser.add_argument(
        "--only-gen",
        action="store_true",
        help="Run only baseline + agent generation (saving to eval_checkpoint.json) and skip RAGAs.",
    )
    parser.add_argument(
        "--only-ragas",
        action="store_true",
        help="Load generated answers from eval_checkpoint.json and run only RAGAs scoring.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore any saved eval_checkpoint.json and start Part 2 from scratch.",
    )
    args = parser.parse_args()

    if args.only_gen and args.only_ragas:
        raise SystemExit("Cannot pass both --only-gen and --only-ragas.")

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    if args.part1:
        engine = RAGEngine()
        run_part1(engine, dataset)
        return

    latest_p1 = _latest_part1_path() if (args.part2 or args.only_ragas) else None
    if latest_p1 is not None:
        part1 = json.loads(latest_p1.read_text(encoding="utf-8"))
        engine = None if args.only_ragas else RAGEngine()
    else:
        engine = RAGEngine()
        part1 = run_part1(engine, dataset)

    run_part2(
        engine,
        dataset,
        part1,
        judge_provider=args.judge_provider,
        judge_model=args.judge_model,
        ragas_batch_size=args.ragas_batch_size,
        ragas_sleep=args.ragas_sleep,
        gen_sleep=args.sleep,
        only_gen=args.only_gen,
        only_ragas=args.only_ragas,
        fresh=args.fresh,
    )


if __name__ == "__main__":
    main()
