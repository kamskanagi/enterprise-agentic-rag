"""Tests for RAGAS evaluation integration.

RAGAS itself is mocked: these tests need neither the ``eval`` extra nor an LLM.
"""

import json
import math
from unittest.mock import MagicMock, patch

import pytest

from atlasrag.src.evaluation.gates import check_gates
from atlasrag.src.evaluation.models import (
    Baseline,
    EvaluationReport,
    EvaluationSample,
    MetricScores,
)
from atlasrag.src.evaluation.ragas_eval import (
    RAGAS_FIELDS,
    RagasResult,
    _nan_mean,
    strip_citations,
)
from atlasrag.src.evaluation.runner import EvaluationRunner, load_dataset


def _sample(query: str, reference: str = "ref") -> EvaluationSample:
    return EvaluationSample(query=query, reference_answer=reference, source_documents=[])


def _graph(answer: str = "Answer [1].", contexts=("ctx a", "ctx b")):
    graph = MagicMock()
    graph.invoke.return_value = {
        "answer": answer,
        "context": [{"content": c} for c in contexts],
    }
    return graph


# ============================================================================
# Helpers
# ============================================================================


class TestStripCitations:
    @pytest.mark.parametrize(
        "text, expected",
        [
            ("Employees get 20 days [1].", "Employees get 20 days ."),
            ("Two sources [1][2] agree.", "Two sources agree."),
            ("Answer here.\n\nSource: [1]", "Answer here."),
            ("Answer.\n\nSources: [1], [2]", "Answer."),
            ("No citations at all.", "No citations at all."),
        ],
    )
    def test_strip_citations(self, text, expected):
        assert strip_citations(text) == expected


class TestNanMean:
    def test_ignores_nan_and_counts_failures(self):
        mean, failures = _nan_mean([1.0, float("nan"), 0.5])
        assert mean == pytest.approx(0.75)
        assert failures == 1

    def test_all_nan_returns_zero(self):
        assert _nan_mean([float("nan"), float("nan")]) == (0.0, 2)


# ============================================================================
# Runner integration
# ============================================================================


class TestRunnerWithRagas:
    def test_ragas_not_called_by_default(self):
        with patch("atlasrag.src.evaluation.ragas_eval.run_ragas") as run_ragas:
            report = EvaluationRunner().evaluate([_sample("Q?")], _graph())
        run_ragas.assert_not_called()
        assert report.mean_scores.ragas_faithfulness == 0.0
        assert report.mean_scores.context_recall == 0.0

    def test_ragas_scores_merged_into_report(self):
        per_row = [
            {
                "ragas_faithfulness": 1.0,
                "answer_relevancy": 0.8,
                "context_precision": 0.9,
                "context_recall": float("nan"),
            },
            {
                "ragas_faithfulness": 0.5,
                "answer_relevancy": 0.6,
                "context_precision": 0.7,
                "context_recall": 1.0,
            },
        ]
        fake = RagasResult(
            per_row=per_row,
            means={
                "ragas_faithfulness": 0.75,
                "answer_relevancy": 0.7,
                "context_precision": 0.8,
                "context_recall": 1.0,
            },
            failures={
                "ragas_faithfulness": 0,
                "answer_relevancy": 0,
                "context_precision": 0,
                "context_recall": 1,
            },
        )
        samples = [_sample("Q1?", "ref one"), _sample("Q2?", "ref two")]

        with patch("atlasrag.src.evaluation.ragas_eval.run_ragas", return_value=fake) as run_ragas:
            report = EvaluationRunner().evaluate(samples, _graph(), use_ragas=True)

        # One batched call, carrying question, answer, contexts and reference
        run_ragas.assert_called_once()
        rows = run_ragas.call_args.args[0]
        assert [r.question for r in rows] == ["Q1?", "Q2?"]
        assert [r.reference for r in rows] == ["ref one", "ref two"]
        assert rows[0].contexts == ["ctx a", "ctx b"]

        # Means come from RAGAS's NaN-aware aggregation
        assert report.mean_scores.ragas_faithfulness == 0.75
        assert report.mean_scores.context_recall == 1.0
        assert report.ragas_failures["context_recall"] == 1

        # Per-sample scores are stored; a NaN becomes 0.0 rather than breaking JSON
        assert report.results[0].scores.context_precision == 0.9
        assert report.results[0].scores.context_recall == 0.0
        assert not math.isnan(report.results[0].scores.context_recall)

    def test_failed_samples_are_not_sent_to_ragas(self):
        graph = MagicMock()
        graph.invoke.side_effect = [
            RuntimeError("LLM down"),
            {"answer": "A [1].", "context": [{"content": "c"}]},
        ]
        fake = RagasResult(
            per_row=[dict.fromkeys(RAGAS_FIELDS, 1.0)],
            means=dict.fromkeys(RAGAS_FIELDS, 1.0),
            failures=dict.fromkeys(RAGAS_FIELDS, 0),
        )
        with patch("atlasrag.src.evaluation.ragas_eval.run_ragas", return_value=fake) as run_ragas:
            report = EvaluationRunner().evaluate(
                [_sample("broken?"), _sample("works?")], graph, use_ragas=True
            )

        rows = run_ragas.call_args.args[0]
        assert [r.question for r in rows] == ["works?"]
        assert report.results[0].scores.ragas_faithfulness == 0.0
        assert report.results[1].scores.ragas_faithfulness == 1.0


# ============================================================================
# Gates and backward compatibility
# ============================================================================


class TestRagasGates:
    def test_old_baseline_without_ragas_scores_still_loads(self):
        old = {
            "timestamp": "2026-01-01T00:00:00Z",
            "scores": {
                "faithfulness": 0.9,
                "citation_coverage": 0.8,
                "answer_relevancy": 0.0,
                "latency_p95": 5.0,
            },
        }
        baseline = Baseline(**json.loads(json.dumps(old)))
        assert baseline.scores.context_recall == 0.0

    def test_ragas_gates_skipped_when_baseline_has_no_ragas(self):
        baseline = Baseline(scores=MetricScores(faithfulness=0.9, citation_coverage=0.9))
        report = EvaluationReport(
            mean_scores=MetricScores(faithfulness=0.9, citation_coverage=0.9, context_recall=0.1)
        )
        assert check_gates(report, baseline) == []

    def test_large_context_recall_drop_fails_gate(self):
        baseline = Baseline(scores=MetricScores(context_recall=0.9))
        report = EvaluationReport(mean_scores=MetricScores(context_recall=0.6))
        gates = [v["metric"] for v in check_gates(report, baseline)]
        assert gates == ["context_recall"]

    def test_small_ragas_noise_passes_gate(self):
        baseline = Baseline(scores=MetricScores(ragas_faithfulness=0.90, context_precision=0.80))
        report = EvaluationReport(
            mean_scores=MetricScores(ragas_faithfulness=0.87, context_precision=0.74)
        )
        assert check_gates(report, baseline) == []


class TestGoldenDataset:
    def test_golden_dataset_references_real_sample_documents(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[3]
        samples = load_dataset(root / "atlasrag/eval/golden_dataset.jsonl")
        available = {p.name for p in (root / "data/samples").iterdir()}

        assert len(samples) >= 10
        for sample in samples:
            assert sample.reference_answer
            assert set(sample.source_documents) <= available, sample.query
