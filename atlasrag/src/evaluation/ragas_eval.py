"""RAGAS Evaluation

LLM-judged quality metrics using the RAGAS framework:

- **faithfulness**: Are the answer's claims supported by the retrieved context?
- **answer_relevancy**: Does the answer address the question?
- **context_precision**: Are the relevant chunks ranked near the top?
- **context_recall**: Does the retrieved context cover the reference answer?

RAGAS is an optional dependency (``pip install -e ".[eval]"``) and is imported
lazily, so the API and the fast CI evaluation never need it. The judge LLM and
embeddings follow the configured ``LLM_PROVIDER`` — no provider is hardcoded.
"""

import logging
import math
import re
from dataclasses import dataclass, field

from atlasrag.src.config.settings import get_settings

logger = logging.getLogger(__name__)

# Maps our MetricScores field names to the column names RAGAS emits.
# Filled from each metric's ``.name`` at runtime, so RAGAS renames don't break us.
RAGAS_FIELDS = ("ragas_faithfulness", "answer_relevancy", "context_precision", "context_recall")

_CITATION_RE = re.compile(r"\s*(Sources?:\s*)?(\[\d+\][,\s]*)+")


@dataclass
class RagasRow:
    """One question/answer/context row to be judged."""

    question: str
    answer: str
    contexts: list[str]
    reference: str


@dataclass
class RagasResult:
    """Per-row scores plus NaN-aware means and failure counts."""

    per_row: list[dict[str, float]] = field(default_factory=list)
    means: dict[str, float] = field(default_factory=dict)
    failures: dict[str, int] = field(default_factory=dict)


def strip_citations(text: str) -> str:
    """Remove ``[1]`` / ``Source: [1]`` markers so the judge sees plain claims."""
    return _CITATION_RE.sub(" ", text).strip()


def _build_judge():
    """Create the RAGAS judge LLM and embeddings from application settings."""
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    settings = get_settings()
    provider = settings.llm_provider

    if provider == "ollama":
        from langchain_ollama import ChatOllama, OllamaEmbeddings

        llm = ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0,
        )
        embeddings = OllamaEmbeddings(
            model=settings.ollama_embedding_model,
            base_url=settings.ollama_base_url,
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        api_key = settings.openai_api_key.get_secret_value()
        llm = ChatOpenAI(model=settings.openai_model, api_key=api_key, temperature=0)
        embeddings = OpenAIEmbeddings(model=settings.openai_embedding_model, api_key=api_key)
    else:
        raise ValueError(
            f"RAGAS evaluation is not supported for LLM_PROVIDER={provider!r} yet; "
            "use 'ollama' or 'openai'."
        )

    logger.info("RAGAS judge: provider=%s", provider)
    return LangchainLLMWrapper(llm), LangchainEmbeddingsWrapper(embeddings)


def _nan_mean(values: list[float]) -> tuple[float, int]:
    """Mean of non-NaN values, plus how many were NaN (judge failures)."""
    valid = [v for v in values if v is not None and not math.isnan(v)]
    failures = len(values) - len(valid)
    return (sum(valid) / len(valid) if valid else 0.0), failures


def run_ragas(rows: list[RagasRow], max_workers: int = 2, timeout: int = 300) -> RagasResult:
    """Judge all rows in one RAGAS batch.

    Args:
        rows: Question/answer/context/reference rows.
        max_workers: Concurrent judge calls (keep low for a local Ollama).
        timeout: Per-call timeout in seconds.

    Returns:
        RagasResult with per-row scores keyed by ``RAGAS_FIELDS``.
    """
    if not rows:
        return RagasResult()

    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )
    from ragas.run_config import RunConfig

    metrics = [
        Faithfulness(),
        ResponseRelevancy(),
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
    ]
    columns = dict(zip(RAGAS_FIELDS, (m.name for m in metrics), strict=True))

    dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": row.question,
                "response": strip_citations(row.answer),
                # RAGAS needs at least one context; an empty string scores as "nothing retrieved"
                "retrieved_contexts": row.contexts or [""],
                "reference": row.reference,
            }
            for row in rows
        ]
    )

    llm, embeddings = _build_judge()
    result = evaluate(
        dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=max_workers, timeout=timeout),
        raise_exceptions=False,
        show_progress=False,
    )
    records = result.to_pandas().to_dict("records")

    per_row = [
        {ours: float(record.get(theirs, float("nan"))) for ours, theirs in columns.items()}
        for record in records
    ]

    means: dict[str, float] = {}
    failures: dict[str, int] = {}
    for ours in RAGAS_FIELDS:
        means[ours], failures[ours] = _nan_mean([r[ours] for r in per_row])
        if failures[ours]:
            logger.warning("RAGAS %s: %d/%d rows failed to score", ours, failures[ours], len(rows))

    return RagasResult(per_row=per_row, means=means, failures=failures)
