"""
main.py
=======
CLI entry point for HireFlow — wires every core module together into
one working pipeline:

    ingestion.py -> parsing.py -> SearchRouter (hybrid_indexer + vector_store)
        -> filters.py -> ReRanker -> MemoryRAG -> RAGEvaluator

This is the first place in the whole project where every module
actually gets used together, end to end, rather than in isolation.

Two integration fixes were made in search_router.py to support this:
    1. SearchRouter.index_resumes()/index_job_descriptions() were added
       so indexing always goes through the router's OWN internal
       HybridIndexer (previously there was no way to index into it at
       all without reaching into a private attribute or accidentally
       creating a disconnected second HybridIndexer).
    2. SearchRouter.search()'s returned dicts now include "text" ---
       previously missing, which would have silently broken
       ReRanker.re_rank_candidates() (it reads candidate["text"]) for
       every result that came from the shallow-search path.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from core.ingestion import DocumentProcessor
from core.parsing import ResumeParser, JobParser
from schema import Resume, JobDescription, CandidateEvaluation
from core.search_router import SearchRouter
from core.filters import apply_filters
from core.re_ranker import ReRanker
from core.memory_rag import MemoryRAG
from core.evaluator import RAGEvaluator, RAGEvaluationMetrics
from utils import get_logger

logger = get_logger(__name__)


class HireFlowPipeline:
    """
    Orchestrates the full HireFlow pipeline: load and parse resumes/JDs,
    index them for search, run searches (optionally filtered), evaluate
    candidates against a specific job, and track everything through
    session memory and RAGAS quality metrics.
    """

    def __init__(self, resume_dir: str = "data/resumes", jd_dir: str = "data/jds"):
        self.processor = DocumentProcessor(resume_dir, jd_dir)
        self.resume_parser = ResumeParser()
        self.job_parser = JobParser()

        # ONE shared SearchRouter. RAGEvaluator accepts an existing
        # router specifically so it doesn't spin up a second, separate
        # set of Pinecone/hybrid-index connections.
        self.router = SearchRouter()
        self.reranker = ReRanker()
        self.memory = MemoryRAG()
        self.evaluator = RAGEvaluator(router=self.router)

        self.resumes: List[Resume] = []
        self.job_descriptions: List[JobDescription] = []

    # ------------------------------------------------------------------
    # Step 1: Load and parse documents
    # ------------------------------------------------------------------

    def load_and_parse_documents(self) -> None:
        """
        Load raw resumes/JDs (ingestion.py's job: PDFs -> clean text +
        an ID), then run each through the LLM parser (parsing.py's job:
        fill in skills/experience/etc. that ingestion.py deliberately
        leaves blank).
        """
        raw_resumes = self.processor.process_resumes()
        raw_jds = self.processor.process_job_descriptions()

        self.resumes = []
        for raw in raw_resumes:
            parsed = self.resume_parser.parse_resume(raw.text, raw.candidate_id)
            if parsed is None:
                logger.warning(f"Skipping resume {raw.candidate_id} — parsing failed.")
                continue
            # parsed also carries raw_text/parsing_method, which aren't
            # Resume fields — filter to exactly what Resume accepts
            # rather than relying on Pydantic's default extra-field
            # behavior, which shouldn't be assumed silently.
            resume_fields = {k: v for k, v in parsed.items() if k in Resume.model_fields}
            self.resumes.append(Resume(**resume_fields))

        self.job_descriptions = []
        for raw in raw_jds:
            parsed = self.job_parser.parse_job_description(raw.text, raw.jd_id)
            if parsed is None:
                logger.warning(f"Skipping job description {raw.jd_id} — parsing failed.")
                continue
            jd_fields = {k: v for k, v in parsed.items() if k in JobDescription.model_fields}
            self.job_descriptions.append(JobDescription(**jd_fields))

        logger.info(
            f"Loaded and parsed {len(self.resumes)} resume(s), "
            f"{len(self.job_descriptions)} job description(s)."
        )

    # ------------------------------------------------------------------
    # Step 2: Index for search
    # ------------------------------------------------------------------

    def index_documents(self) -> None:
        """Index parsed resumes/JDs into the shared SearchRouter, so they become searchable."""
        if self.resumes:
            self.router.index_resumes(self.resumes)
        if self.job_descriptions:
            self.router.index_job_descriptions(self.job_descriptions)
        logger.info("Indexing complete.")

    def add_resumes(self, file_paths: List[Path]) -> List[Resume]:
        """
        Parse and index ONLY the given resume files — used for
        incremental uploads (e.g. Streamlit), where re-running
        load_and_parse_documents() + index_documents() would re-send
        every resume already in data/resumes/ through the LLM parser
        again, not just the newly added ones.

        New resumes are APPENDED to self.resumes (existing ones are
        never re-parsed), then the FULL accumulated list is re-indexed:
            - BM25 rebuilds from self.resumes every time regardless
              (HybridIndexer.index_resumes() replaces its corpus
              wholesale, not incrementally) — this keeps BM25 correct
              and complete.
            - Pinecone's upsert is safe to repeat for already-indexed
              resumes: candidate_id is deterministic (see ingestion.py),
              so re-sending the same resume just overwrites its
              existing vector with identical data, rather than creating
              a duplicate.

        Returns only the newly added Resume objects (for a UI success
        message), not the full accumulated list.
        """
        raw_new = self.processor.process_specific_resumes(file_paths)

        new_resumes: List[Resume] = []
        for raw in raw_new:
            parsed = self.resume_parser.parse_resume(raw.text, raw.candidate_id)
            if parsed is None:
                logger.warning(f"Skipping resume {raw.candidate_id} — parsing failed.")
                continue
            resume_fields = {k: v for k, v in parsed.items() if k in Resume.model_fields}
            new_resumes.append(Resume(**resume_fields))

        self.resumes.extend(new_resumes)
        if self.resumes:
            self.router.index_resumes(self.resumes)

        logger.info(f"Added {len(new_resumes)} new resume(s); {len(self.resumes)} total now indexed.")
        return new_resumes

    # ------------------------------------------------------------------
    # Step 3: Search
    # ------------------------------------------------------------------

    def search_candidates(
        self,
        query: str,
        top_k: int = 5,
        search_mode: str = "auto",
        jd_context: str = "",
        required_skills: Optional[List[str]] = None,
        target_locations: Optional[List[str]] = None,
        min_experience: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Run a search, optionally narrow it with filters.py, and record
        it in session memory. This is the one place in the whole
        project apply_filters() actually gets called.
        """
        results = self.router.search(
            query, top_k=top_k, search_mode=search_mode, jd_context=jd_context
        )

        if required_skills or target_locations or min_experience is not None:
            results = apply_filters(
                results,
                required_skills=required_skills,
                target_locations=target_locations,
                min_experience=min_experience,
            )

        self.memory.record_search(query, len(results))
        return results

    # ------------------------------------------------------------------
    # Step 4: Evaluate
    # ------------------------------------------------------------------

    def evaluate_candidates(
        self, candidates: List[Dict[str, Any]], jd: JobDescription
    ) -> List[CandidateEvaluation]:
        """Score a batch of search results against one specific job description."""
        return self.reranker.re_rank_candidates(candidates, jd)

    def view_candidate(self, candidate_name: str) -> None:
        """Record that a candidate's resume was viewed, for session memory."""
        self.memory.record_candidate_view(candidate_name)

    # ------------------------------------------------------------------
    # Step 5: Quality checks
    # ------------------------------------------------------------------

    def check_search_quality(self, query: str, expected_skills: List[str]) -> RAGEvaluationMetrics:
        """Run a RAGAS quality check on a search, for tracking system performance over time."""
        return self.evaluator.evaluate_search_quality(query, expected_skills)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def get_system_status(self) -> Dict[str, Any]:
        """Report readiness across every component, for a health-check view."""
        return {
            "search": self.router.get_search_stats(),
            "reranker_available": self.reranker.is_available(),
            "memory": self.memory.get_memory_stats(),
            "resumes_loaded": len(self.resumes),
            "job_descriptions_loaded": len(self.job_descriptions),
        }


# ----------------------------------------------------------------------
# Simple interactive CLI
# ----------------------------------------------------------------------


def _print_menu() -> None:
    print("\n=== HireFlow CLI ===")
    print("1. Load and index documents")
    print("2. Search candidates")
    print("3. Check search quality (RAGAS)")
    print("4. View system status")
    print("5. Export evaluation history")
    print("0. Exit")


def main() -> None:
    pipeline = HireFlowPipeline()

    while True:
        _print_menu()
        choice = input("Choose an option: ").strip()

        if choice == "1":
            pipeline.load_and_parse_documents()
            pipeline.index_documents()
            print(
                f"Indexed {len(pipeline.resumes)} resume(s), "
                f"{len(pipeline.job_descriptions)} job description(s)."
            )

        elif choice == "2":
            query = input("Search query: ").strip()
            results = pipeline.search_candidates(query)
            for r in results:
                score = r.get("score") or 0.0
                print(f"  {r.get('name')} (score={score:.3f})")

        elif choice == "3":
            query = input("Search query: ").strip()
            skills_input = input("Expected skills (comma-separated): ").strip()
            expected_skills = [s.strip() for s in skills_input.split(",") if s.strip()]
            metrics = pipeline.check_search_quality(query, expected_skills)
            print(metrics.to_dict())

        elif choice == "4":
            print(pipeline.get_system_status())

        elif choice == "5":
            pipeline.evaluator.export_evaluations()

        elif choice == "0":
            print("Goodbye!")
            break

        else:
            print("Invalid option, try again.")


if __name__ == "__main__":
    main()