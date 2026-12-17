import json
from pathlib import Path
import pytest
from deepeval import assert_test
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase
from src.rag_v1 import RAGResponse, query_rag

GOLDEN_PATH = Path("data/golden_dataset.json")
JUDGE_MODEL = "gpt-4o-mini"  # Swap to "gpt-4o" if Icelandic judge quality is noisy
MAX_LATENCY_SEC = 5.0


def load_golden_dataset() -> list[dict]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "case",
    load_golden_dataset(),
    ids=lambda c: f"{c['id']}_{c['failure_tag']}",
)
def test_rag_v1(case: dict):
    res = query_rag(case["query"])

    # --- Tier 1: Deterministic Checks (Fast, Free, Hard Failures) ---
    assert isinstance(res, RAGResponse)
    assert len(res.answer.strip()) > 0, "Empty answer returned."
    assert len(res.retrieved_chunks) > 0, "No context chunks retrieved."
    assert res.latency_sec <= MAX_LATENCY_SEC, (
        f"Latency {res.latency_sec}s exceeded {MAX_LATENCY_SEC}s ceiling."
    )

    # --- Tier 2: Probabilistic Checks (LLM-as-a-Judge) ---
    test_case = LLMTestCase(
        input=case["query"],
        actual_output=res.answer,
        expected_output=case["expected_answer"],
        retrieval_context=res.retrieved_chunks,
    )

    metrics = [
        FaithfulnessMetric(threshold=0.7, model=JUDGE_MODEL,
                           include_reason=True),
        AnswerRelevancyMetric(
            threshold=0.7, model=JUDGE_MODEL, include_reason=True),
        ContextualRecallMetric(
            threshold=0.7, model=JUDGE_MODEL, include_reason=True),
    ]

    assert_test(test_case, metrics)
