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

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import context_recall, faithfulness

from agent import AgentConfig, RAGAgent, is_abstention
from rag_engine import RAGEngine

warnings.filterwarnings("ignore", category=DeprecationWarning)

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"
DATASET_PATH = BASE_DIR / "eval_dataset.json"
PART1_PATH = RESULTS_DIR / "eval_part1.json"
RESULTS_JSON_PATH = RESULTS_DIR / "results.json"
RESULTS_MD_PATH = RESULTS_DIR / "eval_results.md"

MODES = ("dense", "hybrid", "hybrid_rerank")
THRESHOLDS = (-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0)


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


def _run_ragas_batched(
    rows: list[dict],
    judge_llm: LangchainLLMWrapper,
    judge_emb: LangchainEmbeddingsWrapper,
    batch_size: int = 4,
    sleep_s: float = 2.0,
) -> tuple[float, float, list[dict]]:
    """Run RAGAs faithfulness & context_recall in small batches with retries."""
    all_records: list[dict] = []
    run_cfg = RunConfig(max_workers=1, max_retries=8, max_wait=30, timeout=180)

    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        ds = EvaluationDataset.from_list(batch)
        last_err: Exception | None = None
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
                for rec in df.to_dict(orient="records"):
                    all_records.append(
                        {
                            "user_input": rec.get("user_input", ""),
                            "faithfulness": (
                                None
                                if rec.get("faithfulness") is None
                                or (
                                    isinstance(rec.get("faithfulness"), float)
                                    and math.isnan(rec["faithfulness"])
                                )
                                else round(float(rec["faithfulness"]), 4)
                            ),
                            "context_recall": (
                                None
                                if rec.get("context_recall") is None
                                or (
                                    isinstance(rec.get("context_recall"), float)
                                    and math.isnan(rec["context_recall"])
                                )
                                else round(float(rec["context_recall"]), 4)
                            ),
                        }
                    )
                last_err = None
                break
            except Exception as err:
                last_err = err
                time.sleep(sleep_s * (attempt + 2))
        if last_err is not None:
            raise last_err
        if start + batch_size < len(rows):
            time.sleep(sleep_s)

    faith_vals = [r["faithfulness"] for r in all_records if r["faithfulness"] is not None]
    recall_vals = [r["context_recall"] for r in all_records if r["context_recall"] is not None]
    mean_faith = round(statistics.mean(faith_vals), 4) if faith_vals else 0.0
    mean_recall = round(statistics.mean(recall_vals), 4) if recall_vals else 0.0
    return mean_faith, mean_recall, all_records


def _build_ragas_judge(engine: RAGEngine) -> tuple[LangchainLLMWrapper, LangchainEmbeddingsWrapper]:
    judge_model = engine.llm_models[0] if engine.llm_models else "gemini-3.5-flash-lite"
    llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(model=judge_model, temperature=0.0)
    )
    emb = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    )
    return llm, emb


def _fmt_metric(val: float | None, is_pct: bool = False) -> str:
    if val is None:
        return "—"
    return f"{val:.1%}" if is_pct else f"{val:.3f}"


def run_part2(engine: RAGEngine, dataset: list[dict], part1: dict) -> dict:
    answerable = [c for c in dataset if c["type"] != "trap"]
    traps = [c for c in dataset if c["type"] == "trap"]

    # 1. Single-shot Hybrid + Rerank generation baseline
    print(f"\n=== Running Hybrid + Rerank Baseline (n={len(dataset)}) ===")
    hr_ragas_rows: list[dict] = []
    hr_details: list[dict] = []
    hr_trap_abstained = 0

    for idx, case in enumerate(dataset, start=1):
        hits = engine.retrieve(case["question"], top_k=5, fetch_k=15, mode="hybrid_rerank")
        ranked = [
            (h["score"], h["text"], {"source": h["source"], "page": h["page"]})
            for h in hits
        ]
        answer = engine.generate_answer(case["question"], ranked)
        abstained = is_abstention(answer)
        if case["type"] == "trap":
            if abstained:
                hr_trap_abstained += 1
        else:
            hr_ragas_rows.append(
                {
                    "user_input": case["question"],
                    "retrieved_contexts": [h["text"] for h in hits],
                    "response": answer,
                    "reference": case["reference_answer"],
                }
            )
        hr_details.append(
            {
                "id": case["id"],
                "type": case["type"],
                "abstained": abstained,
                "answer": answer,
                "top_hit": (
                    {"source": hits[0]["source"], "page": hits[0]["page"], "score": round(hits[0]["score"], 4)}
                    if hits
                    else None
                ),
            }
        )
        print(f"  [{idx}/{len(dataset)}] {case['id']} ({case['type']}) abstained={abstained}")
        time.sleep(1.5)

    hr_trap_rate = round(hr_trap_abstained / len(traps), 4) if traps else 0.0

    # 2. Full LangGraph Agent
    print(f"\n=== Running Full LangGraph Agent (min_rerank_score={AgentConfig().min_rerank_score}, n={len(dataset)}) ===")
    agent = RAGAgent(engine, AgentConfig())
    agent_ragas_rows: list[dict] = []
    agent_details: list[dict] = []
    agent_r5s: list[float] = []
    agent_mrrs: list[float] = []
    agent_trap_abstained = 0

    for idx, case in enumerate(dataset, start=1):
        res = agent.run(case["question"], history=case.get("history", []))
        ctx = res.get("context", [])
        abstained = bool(res.get("abstained", False))

        if case["type"] == "trap":
            if abstained:
                agent_trap_abstained += 1
        else:
            r5 = recall_at_k(ctx, case["gold"], 5)
            mrr = mrr_at_k(ctx, case["gold"], 5)
            agent_r5s.append(r5)
            agent_mrrs.append(mrr)
            agent_ragas_rows.append(
                {
                    "user_input": res.get("standalone") or case["question"],
                    "retrieved_contexts": [h["text"] for h in ctx],
                    "response": res.get("answer", ""),
                    "reference": case["reference_answer"],
                }
            )

        agent_details.append(
            {
                "id": case["id"],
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
        )
        print(
            f"  [{idx}/{len(dataset)}] {case['id']} ({case['type']}) "
            f"intent={res.get('intent')} abstained={abstained} latency={res.get('latency_s')}s"
        )
        time.sleep(2.0)

    agent_r5 = round(statistics.mean(agent_r5s), 4) if agent_r5s else 0.0
    agent_mrr = round(statistics.mean(agent_mrrs), 4) if agent_mrrs else 0.0
    agent_trap_rate = round(agent_trap_abstained / len(traps), 4) if traps else 0.0

    # 3. RAGAs Judge Scoring
    print("\n=== Scoring Faithfulness & Context Recall with RAGAs ===")
    judge_llm, judge_emb = _build_ragas_judge(engine)

    print("  Evaluating Hybrid + Rerank (n={})...".format(len(hr_ragas_rows)))
    hr_faith, hr_ctx_recall, hr_ragas_records = _run_ragas_batched(
        hr_ragas_rows, judge_llm, judge_emb, batch_size=4, sleep_s=2.0
    )
    time.sleep(2.0)

    print("  Evaluating Full LangGraph Agent (n={})...".format(len(agent_ragas_rows)))
    agent_faith, agent_ctx_recall, agent_ragas_records = _run_ragas_batched(
        agent_ragas_rows, judge_llm, judge_emb, batch_size=4, sleep_s=2.0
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

    results_payload = {
        "config": {
            "dataset_counts": part1["dataset_counts"],
            "min_rerank_score": AgentConfig().min_rerank_score,
            "judge_model": engine.llm_models[0] if engine.llm_models else "gemini-3.5-flash-lite",
        },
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

    md_lines = [
        "# PDF RAG Evaluation Results",
        "",
        f"- **Dataset:** {part1['dataset_counts']['total']} cases "
        f"({part1['dataset_counts']['answerable']} answerable, {part1['dataset_counts']['trap']} traps)",
        f"- **Calibrated `AgentConfig.min_rerank_score`:** `{AgentConfig().min_rerank_score}`",
        f"- **RAGAs Judge LLM:** `{results_payload['config']['judge_model']}` + `all-MiniLM-L6-v2`",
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
    args = parser.parse_args()

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    engine = RAGEngine()

    if args.part1:
        run_part1(engine, dataset)
        return

    latest_p1 = _latest_part1_path() if args.part2 else None
    if latest_p1 is not None:
        part1 = json.loads(latest_p1.read_text(encoding="utf-8"))
    else:
        part1 = run_part1(engine, dataset)

    run_part2(engine, dataset, part1)


if __name__ == "__main__":
    main()
