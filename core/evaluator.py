"""
core/evaluator.py
==================
RAG quality evaluation for HireFlow, using RAGAS.

    SearchRouter -> MemoryRAG -> Evaluator

Building a search system isn't just about retrieval -- it's about
QUALITY. Without evaluation, there's no way to know whether search
results are actually relevant, whether retrieved context is precise
or noisy, or whether a generated summary is faithful to what was
actually retrieved. This module is HireFlow's QA system: it runs a
real search, scores the results with RAGAS, and keeps a timestamped
history of every evaluation for tracking quality over time.

Implementation notes 
  - `from ragas.metrics import answer_relevancy, ...` is deprecated as
    of ragas 0.4 in favor of `ragas.metrics.collections`, and is
    scheduled for removal in ragas 1.0. It's used here anyway because
    it still works (with a deprecation warning) under this project's
    pinned version, and matches the session's intended design.

  - The dataset columns RAGAS actually requires under this version are
    user_input / response / retrieved_contexts / reference -- NOT the
    question / answer / contexts / ground_truth naming the session doc
    uses, which reflects an older ragas release. prepare_ragas_data()
    below uses the verified real column names so evaluate_with_ragas()
    actually runs rather than failing on a column-name mismatch.
"""

import csv
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from datasets import Dataset
from langchain_google_genai import ChatGoogleGenerativeAI
from ragas import evaluate
from ragas.metrics import answer_correctness, answer_relevancy, context_precision, faithfulness

from config import GEMINI_API_KEY, LLM_MODEL
from embeddings import get_embeddings
from core.search_router import SearchRouter
from core.re_ranker import ReRanker
from schema import JobDescription
from utils import get_logger

logger = get_logger(__name__)

# Weighted overall score, per the session's design:
# 30% relevancy, 30% precision, 20% faithfulness, 20% correctness.
_WEIGHT_ANSWER_RELEVANCY = 0.30
_WEIGHT_CONTEXT_PRECISION = 0.30
_WEIGHT_FAITHFULNESS = 0.20
_WEIGHT_ANSWER_CORRECTNESS = 0.20

# Low temperature: RAGAS uses this LLM as a judge -- consistent scoring
# matters far more than creative variation between runs.
_EVALUATOR_TEMPERATURE = 0.1


@dataclass
class RAGEvaluationMetrics:
    """Structured result of one evaluation run -- one row of quality scores."""

    answer_relevancy: float
    context_precision: float
    faithfulness: float
    answer_correctness: float
    overall_score: float

    def to_dict(self) -> Dict[str, float]:
        """Plain dict form, for logging, exporting, or JSON serialization."""
        return asdict(self)


def _zero_metrics() -> RAGEvaluationMetrics:
    """A fresh all-zero result, returned whenever real scoring isn't possible."""
    return RAGEvaluationMetrics(
        answer_relevancy=0.0,
        context_precision=0.0,
        faithfulness=0.0,
        answer_correctness=0.0,
        overall_score=0.0,
    )


class RAGEvaluator:
    """
    Runs real searches through SearchRouter, scores the results with
    RAGAS, and keeps a timestamped history for trend analysis.
    """

    def __init__(self, router: Optional[SearchRouter] = None, reranker: Optional[ReRanker] = None):
        # Reuses existing components if the caller already has them
        # (avoids spinning up a second Pinecone/hybrid-index connection
        # or a second LLM client), or builds fresh ones if not.
        self.router = router or SearchRouter()
        self.reranker = reranker or ReRanker()

        self.ragas_metrics = [answer_relevancy, context_precision, faithfulness, answer_correctness]
        self.evaluation_history: List[Dict[str, Any]] = []

        if GEMINI_API_KEY:
            try:
                self.llm = ChatGoogleGenerativeAI(
                    model=LLM_MODEL,
                    google_api_key=GEMINI_API_KEY,
                    temperature=_EVALUATOR_TEMPERATURE,
                )
            except Exception as e:
                logger.error(f"Failed to initialize evaluator LLM: {e}")
                self.llm = None
        else:
            logger.warning("GEMINI_API_KEY not set — RAGEvaluator cannot run RAGAS scoring.")
            self.llm = None

        self.embeddings = get_embeddings()

    def is_available(self) -> bool:
        """Whether this evaluator can actually run RAGAS scoring right now."""
        return self.llm is not None and self.embeddings is not None

    # ------------------------------------------------------------------
    # Main entrypoint
    # ------------------------------------------------------------------

    def evaluate_search_quality(
        self,
        query: str,
        expected_skills: List[str],
        search_mode: str = "deep",
        top_k: int = 5,
        jd: Optional[JobDescription] = None,
    ) -> RAGEvaluationMetrics:
        """
        Run a real search for `query` via SearchRouter, generate a real
        evaluation for each result via ReRanker, then score THAT
        generated output against `expected_skills` using RAGAS.

        `jd` is optional: if not provided, an ad-hoc JobDescription is
        built from `query` and `expected_skills`, so this method's
        signature stays usable exactly as documented
        (evaluate_search_quality("Python developer", ["Python", "SQL"]))
        while still giving ReRanker a real JobDescription to generate
        against — evaluate_candidate() requires one.

        Returns zeroed metrics (never raises) if the search comes back
        empty or RAGAS scoring isn't available (no LLM/embeddings) --
        every call is still recorded to history either way, so a
        failed evaluation is visible in get_evaluation_summary() rather
        than silently missing.
        """
        results = self.router.search(query, top_k=top_k, search_mode=search_mode)

        if not results:
            logger.warning(f"No search results for {query!r} — returning zeroed metrics.")
            metrics = _zero_metrics()
            self._record(query, expected_skills, search_mode, metrics)
            return metrics

        if not self.is_available():
            logger.warning("RAGAS scoring unavailable (no LLM/embeddings) — returning zeroed metrics.")
            metrics = _zero_metrics()
            self._record(query, expected_skills, search_mode, metrics)
            return metrics

        if jd is None:
            jd = JobDescription(
                jd_id=str(uuid.uuid4()),
                title=query,
                text=(
                    f"{query}. Required skills: {', '.join(expected_skills)}."
                    if expected_skills
                    else query
                ),
                required_skills=expected_skills,
            )

        evaluation_data = self.prepare_ragas_data(query, results, expected_skills, jd)

        if not evaluation_data:
            logger.warning(f"No candidates could be evaluated for {query!r} — returning zeroed metrics.")
            metrics = _zero_metrics()
            self._record(query, expected_skills, search_mode, metrics)
            return metrics

        try:
            metrics = self.evaluate_with_ragas(evaluation_data)
        except Exception as e:
            logger.error(f"RAGAS evaluation failed for {query!r}: {e}")
            metrics = _zero_metrics()

        self._record(query, expected_skills, search_mode, metrics)
        return metrics

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------

    def prepare_ragas_data(
        self,
        query: str,
        results: List[Dict[str, Any]],
        expected_skills: List[str],
        jd: JobDescription,
    ) -> List[Dict[str, Any]]:
        """
        Convert raw SearchRouter results into the shape RAGAS actually
        requires: one row per candidate, with user_input / response /
        retrieved_contexts / reference columns.

        - retrieved_contexts: what was actually retrieved (candidate's
          skills, as a short context string).
        - reference: a ground-truth label (Excellent/Good/Moderate/Poor)
          describing how well the candidate's skills match what was
          expected, used as the "correct" answer to compare against.
        - response: ReRanker's REAL generated summary for this
          candidate against `jd` -- not a templated stand-in. RAGAS's
          faithfulness/relevancy metrics are designed to judge whether
          a GENERATED answer is grounded in retrieved context; scoring
          anything else means those metrics aren't measuring what they
          claim to.

        Runs ReRanker.re_rank_candidates() ONCE for the whole batch
        (re_rank_candidates() sorts by fit_score, so results are
        matched back to their original metadata by candidate_id, not
        by list position).
        """
        expected_lower = {s.lower() for s in expected_skills}
        results_by_id = {r.get("candidate_id"): r for r in results}

        evaluations = self.reranker.re_rank_candidates(results, jd)
        rows = []

        for evaluation in evaluations:
            result = results_by_id.get(evaluation.candidate_id, {})
            metadata = result.get("metadata", {})
            name = metadata.get("name", "Unknown candidate")
            candidate_skills = metadata.get("skills") or []
            candidate_lower = {s.lower() for s in candidate_skills}

            context = f"{name}: skills include {', '.join(candidate_skills) or 'none listed'}."

            matched = expected_lower & candidate_lower
            match_ratio = len(matched) / len(expected_lower) if expected_lower else 1.0
            ground_truth_label = self._skill_match_label(match_ratio)

            rows.append(
                {
                    "user_input": query,
                    "retrieved_contexts": [context],
                    "reference": ground_truth_label,
                    "response": evaluation.summary,
                }
            )

        return rows

    @staticmethod
    def _skill_match_label(match_ratio: float) -> str:
        """Translate a raw skill-overlap ratio into a human label, per the session's ground-truth spec."""
        if match_ratio >= 0.8:
            return "Excellent"
        if match_ratio >= 0.5:
            return "Good"
        if match_ratio > 0:
            return "Moderate"
        return "Poor"

    # ------------------------------------------------------------------
    # RAGAS scoring
    # ------------------------------------------------------------------

    def evaluate_with_ragas(self, evaluation_data: List[Dict[str, Any]]) -> RAGEvaluationMetrics:
        """Run the prepared rows through RAGAS and combine them into one weighted overall score."""
        dataset = Dataset.from_list(evaluation_data)

        results = evaluate(
            dataset,
            metrics=self.ragas_metrics,
            llm=self.llm,
            embeddings=self.embeddings,
        )

        scores = results.to_pandas().mean(numeric_only=True)

        relevancy = float(scores.get("answer_relevancy", 0.0))
        precision = float(scores.get("context_precision", 0.0))
        faithful = float(scores.get("faithfulness", 0.0))
        correctness = float(scores.get("answer_correctness", 0.0))

        overall = (
            relevancy * _WEIGHT_ANSWER_RELEVANCY
            + precision * _WEIGHT_CONTEXT_PRECISION
            + faithful * _WEIGHT_FAITHFULNESS
            + correctness * _WEIGHT_ANSWER_CORRECTNESS
        )

        return RAGEvaluationMetrics(
            answer_relevancy=relevancy,
            context_precision=precision,
            faithfulness=faithful,
            answer_correctness=correctness,
            overall_score=overall,
        )

    # ------------------------------------------------------------------
    # History, summaries, and export
    # ------------------------------------------------------------------

    def _record(
        self,
        query: str,
        expected_skills: List[str],
        search_mode: str,
        metrics: RAGEvaluationMetrics,
    ) -> None:
        """Append one timestamped evaluation entry to the in-memory history."""
        self.evaluation_history.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "query": query,
                "expected_skills": ", ".join(expected_skills),
                "search_mode": search_mode,
                **metrics.to_dict(),
            }
        )

    def get_evaluation_summary(self) -> Dict[str, float]:
        """Average every metric across all evaluations run so far. Empty dict if none have run yet."""
        if not self.evaluation_history:
            return {}

        keys = ["answer_relevancy", "context_precision", "faithfulness", "answer_correctness", "overall_score"]
        return {
            key: sum(entry[key] for entry in self.evaluation_history) / len(self.evaluation_history)
            for key in keys
        }

    def export_evaluations(self, file_path: str = "evaluation_history.csv") -> bool:
        """Save every recorded evaluation to a CSV file for external review. Returns False if there's nothing to export."""
        if not self.evaluation_history:
            logger.warning("No evaluations recorded yet — nothing to export.")
            return False

        try:
            with open(file_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(self.evaluation_history[0].keys()))
                writer.writeheader()
                writer.writerows(self.evaluation_history)
            logger.info(f"Exported {len(self.evaluation_history)} evaluation(s) to {file_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to export evaluations: {e}")
            return False


if __name__ == "__main__":
    # Quick manual smoke test (requires a real GEMINI_API_KEY, Pinecone
    # index, and indexed resumes to actually score anything):
    #   python -m core.evaluator
    evaluator = RAGEvaluator()
    metrics = evaluator.evaluate_search_quality("Python developer", ["Python", "SQL"])
    print(metrics.to_dict())
    print("Summary:", evaluator.get_evaluation_summary())