"""Part 1 offline evaluation: retrieval ablation (dense vs hybrid vs hybrid_rerank)
and CrossEncoder threshold calibration for AgentConfig.min_rerank_score.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from rag_engine import RAGEngine

DATASET_PATH = Path(__file__).with_name("eval_dataset.json")
OUTPUT_PATH = Path(__file__).with_name("eval_part1.json")
MODES = ("dense", "hybrid", "hybrid_rerank")
THRESHOLDS = (-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0)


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


def main() -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    answerable = [c for c in dataset if c["type"] != "trap"]
    traps = [c for c in dataset if c["type"] == "trap"]

    engine = RAGEngine()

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

    print("\n=== Retrieval Ablation (Answerable Questions, n={}) ===".format(len(answerable)))
    print(f"{'Mode':<16} {'Recall@1':>10} {'Recall@3':>10} {'Recall@5':>10} {'MRR':>10}")
    print("-" * 60)
    for mode in MODES:
        m = retrieval_metrics[mode]
        print(
            f"{mode:<16} {m['recall_1']:>10.3f} {m['recall_3']:>10.3f} "
            f"{m['recall_5']:>10.3f} {m['mrr']:>10.3f}"
        )

    # CrossEncoder top-1 scores for answerable vs trap questions
    ans_scores: list[float] = []
    for case, detail in zip(answerable, per_mode_details["hybrid_rerank"]):
        top_score = detail["top_hits"][0]["score"] if detail["top_hits"] else float("-inf")
        ans_scores.append(top_score)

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

    out_payload = {
        "dataset_counts": {
            "total": len(dataset),
            "answerable": len(answerable),
            "trap": len(traps),
        },
        "retrieval_metrics": retrieval_metrics,
        "score_summary": {
            "answerable": ans_summary,
            "trap": trap_summary,
        },
        "threshold_sweep": sweep_table,
        "trap_details": trap_details,
        "per_mode_details": per_mode_details,
    }
    OUTPUT_PATH.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nSaved Part 1 evaluation report to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
