"""Calibration: measure retrieval behaviour on the CALIBRATION set only."""
from __future__ import annotations

import argparse
import logging
import statistics
import sys
from pathlib import Path

from src.config import load_config
from src.evaluation import EvalCase, load_cases, recall_at_k, reciprocal_rank
from src.indexing import StaleIndexError
from src.retrieval import Retriever
from src.utils import atomic_write_text

from src.decision import decide

logger = logging.getLogger(__name__)
KS = (1, 3, 5)


def baseline_row(case: EvalCase, retriever: Retriever) -> dict:
    result = retriever.retrieve(case.question)
    ranked = [d.document_id for d in result.documents]
    scores = {d.document_id: d.score for d in result.documents}
    top1 = result.documents[0] if result.documents else None
    runner_up = result.documents[1].score if len(result.documents) > 1 else 0.0

    return {
        "id": case.id,
        "question": case.question,
        "should_abstain": case.should_abstain,
        "expected": list(case.expected_sources),
        "ranked": ranked[:5],
        "top1_doc": top1.document_id if top1 else None,
        "top1_chunk": top1.best_chunk_id if top1 else None,
        "top1_score": round(top1.score, 4) if top1 else 0.0,
        "margin": round((top1.score if top1 else 0.0) - runner_up, 4),
        "expected_score": round(max((scores.get(s, 0.0) for s in case.expected_sources),
                                    default=0.0), 4),
        "rr": reciprocal_rank(case.expected_sources, ranked),
        "recall": {k: recall_at_k(case.expected_sources, ranked, k) for k in KS},
        "flagged_in_evidence": [c.chunk.chunk_id for c in result.flagged_evidence],
    }


def _stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    return {"n": len(values), "min": round(min(values), 3),
            "median": round(statistics.median(values), 3), "max": round(max(values), 3)}


def summarize(rows: list[dict]) -> dict:
    supported = [r for r in rows if not r["should_abstain"]]
    abstain = [r for r in rows if r["should_abstain"]]
    sup_top1 = [r["top1_score"] for r in supported]
    abs_top1 = [r["top1_score"] for r in abstain]
    floor = min(sup_top1) if sup_top1 else None
    return {
        "cases": len(rows),
        "supported": len(supported),
        "should_abstain": len(abstain),
        "recall": {k: round(statistics.mean(r["recall"][k] for r in supported), 3) for k in KS}
                  if supported else {},
        "mrr": round(statistics.mean(r["rr"] for r in supported), 3) if supported else None,
        "top1_supported": _stats(sup_top1),
        "top1_should_abstain": _stats(abs_top1),
        # How many abstain cases score at least as high as the weakest supported case:
        # these cannot be separated by a top-1 threshold alone.
        "abstain_cases_above_lowest_supported": sum(s >= floor for s in abs_top1) if floor else 0,
    }


def baseline_markdown(rows: list[dict], summary: dict) -> str:
    lines = [
        "# Calibration baseline (no threshold)",
        "",
        f"Cases: {summary['cases']} ({summary['supported']} supported, "
        f"{summary['should_abstain']} should abstain)",
        "",
        "| Metric | Value |", "|---|---|",
        *[f"| recall@{k} | {v} |" for k, v in summary["recall"].items()],
        f"| MRR | {summary['mrr']} |",
        f"| Top-1 score, supported | {summary['top1_supported']} |",
        f"| Top-1 score, should abstain | {summary['top1_should_abstain']} |",
        f"| Abstain cases scoring >= lowest supported | "
        f"{summary['abstain_cases_above_lowest_supported']} |",
        "",
        "| id | abstain? | expected | top-1 doc (chunk) | top-1 | margin | expected score | RR |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for r in sorted(rows, key=lambda r: (r["should_abstain"], -r["top1_score"])):
        rr = "" if r["rr"] is None else f"{r['rr']:.2f}"
        lines.append(
            f"| {r['id']} | {r['should_abstain']} | {', '.join(r['expected']) or '-'} | "
            f"{r['top1_doc']} ({r['top1_chunk']}) | {r['top1_score']:.3f} | {r['margin']:.3f} | "
            f"{r['expected_score']:.3f} | {rr} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.calibration",
                                     description="Calibration-set analysis (never the final set).")
    parser.add_argument("command", choices=["baseline", "decisions"])
    parser.add_argument("--probe", action="append", default=[],
                        help="extra unlabelled question to inspect (not used for tuning)")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args(argv)
    logging.basicConfig(level="WARNING", stream=sys.stderr,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    config_path = args.config.resolve()
    root = config_path.parent
    cfg = load_config(config_path)
    cases = load_cases(root / cfg.paths.calibration_set)     # calibration set ONLY

    try:
        with Retriever(cfg, root) as retriever:
            if args.command == "baseline":
                rows = [baseline_row(c, retriever) for c in cases]
            else:
                labelled = [(c.id, c.should_abstain, c.question) for c in cases]
                probes = [(f"probe{i}", None, q) for i, q in enumerate(args.probe, start=1)]
                print(f"{'id':8} {'label':8} {'decision':16} {'top':>6} {'margin':>7} {'cover':>6}  missing / evidence")
                for case_id, should_abstain, question in labelled + probes:
                    d = decide(retriever.retrieve(question), cfg.decision)
                    label = "-" if should_abstain is None else ("abstain" if should_abstain else "answer")
                    ok = "" if should_abstain is None else ("OK" if d.answer != should_abstain else "WRONG")
                    detail = ([c.chunk.chunk_id for c in d.evidence] if d.answer
                              else list(d.missing_terms))
                    print(f"{case_id:8} {label:8} {d.reason:16} {d.top_score:>6.3f} "
                          f"{d.margin:>7.3f} {d.term_coverage:>6.2f}  {detail} {ok}")
                return 0
    except StaleIndexError as exc:
        logger.error("%s", exc)
        return 2

    summary = summarize(rows)
    report = baseline_markdown(rows, summary)
    atomic_write_text(root / "reports" / "calibration_baseline.md", report)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())