#!/usr/bin/env python3
"""Evaluation Script

Runs the golden dataset evaluation suite and optionally compares to a baseline.

Usage:
    python -m atlasrag.scripts.evaluate
    python -m atlasrag.scripts.evaluate --dataset path/to/dataset.jsonl
    python -m atlasrag.scripts.evaluate --save-baseline baseline.json
    python -m atlasrag.scripts.evaluate --compare-to baseline.json
    python -m atlasrag.scripts.evaluate --ragas          # + LLM-judged RAGAS metrics
    python -m atlasrag.scripts.evaluate --ragas --output report.json
"""

import argparse
import sys
from pathlib import Path

from atlasrag.src.evaluation.baseline import load_baseline, save_baseline
from atlasrag.src.evaluation.gates import check_gates
from atlasrag.src.evaluation.runner import EvaluationRunner, load_dataset


def main():
    parser = argparse.ArgumentParser(description="AtlasRAG Evaluation Suite")
    parser.add_argument(
        "--dataset",
        default="atlasrag/eval/golden_dataset.jsonl",
        help="Path to golden dataset JSONL file",
    )
    parser.add_argument(
        "--save-baseline",
        default=None,
        help="Save evaluation results as a baseline to this path",
    )
    parser.add_argument(
        "--compare-to",
        default=None,
        help="Compare results against a stored baseline using the quality gates",
    )
    parser.add_argument(
        "--ragas",
        action="store_true",
        help="Also compute RAGAS metrics (faithfulness, answer relevancy, "
        "context precision/recall). Requires: pip install -e '.[eval]'",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write the full per-sample report as JSON to this path",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("AtlasRAG Evaluation Suite")
    print("=" * 70)

    # Load dataset
    print(f"\nLoading dataset from: {args.dataset}")
    samples = load_dataset(args.dataset)
    print(f"Loaded {len(samples)} evaluation samples")

    # Create graph
    print("\nInitializing agent graph...")
    try:
        from atlasrag.src.agents.graph import create_agent_graph

        graph = create_agent_graph()
    except Exception as e:
        print(f"Warning: Could not create agent graph ({e})")
        print("Running in dry-run mode with no graph execution")
        graph = None

    if graph is None:
        print("\nNo graph available. Exiting.")
        sys.exit(0)

    # Run evaluation
    runner = EvaluationRunner()
    print(f"\nRunning evaluation on {len(samples)} samples...")
    if args.ragas:
        print("RAGAS enabled — each sample is also scored by the judge LLM (slow)")
    report = runner.evaluate(samples, graph, use_ragas=args.ragas)

    # Print results
    print("\n" + "=" * 70)
    print("Results")
    print("=" * 70)
    print(f"  Faithfulness (proxy): {report.mean_scores.faithfulness:.2%}")
    print(f"  Citation Coverage:    {report.mean_scores.citation_coverage:.2%}")
    print(f"  Latency (p95):        {report.mean_scores.latency_p95:.3f}s")
    if args.ragas:
        n = len(report.results)
        fails = report.ragas_failures
        print("\n  RAGAS (LLM-judged)")
        for label, key in (
            ("Faithfulness", "ragas_faithfulness"),
            ("Answer Relevancy", "answer_relevancy"),
            ("Context Precision", "context_precision"),
            ("Context Recall", "context_recall"),
        ):
            note = f"  ({fails[key]}/{n} unscored)" if fails.get(key) else ""
            print(f"  {label + ':':<22}{getattr(report.mean_scores, key):.2%}{note}")
    if args.output:
        Path(args.output).write_text(report.model_dump_json(indent=2, by_alias=True))
        print(f"\nFull report written to: {args.output}")

    # Save baseline
    if args.save_baseline:
        save_baseline(report, args.save_baseline)
        print(f"\nBaseline saved to: {args.save_baseline}")

    # Compare to baseline
    exit_code = 0
    if args.compare_to:
        print(f"\nComparing to baseline: {args.compare_to}")
        baseline = load_baseline(args.compare_to)
        violations = check_gates(report, baseline)

        if violations:
            print("\nQUALITY GATES FAILED:")
            for v in violations:
                print(
                    f"  {v['gate']}: {v['current']:.4f} "
                    f"(baseline: {v['baseline']:.4f}, change: {v['delta']:.4f}, "
                    f"allowed: {v['threshold']:.2f})"
                )
            exit_code = 1
        else:
            print("\nAll quality gates passed.")

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
