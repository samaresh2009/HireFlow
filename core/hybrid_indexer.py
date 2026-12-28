"""
core/hybrid_indexer.py
=======================
Combines semantic (vector) search with keyword (BM25) search for HireFlow.

    ingestion.py -> parsing.py -> hybrid_indexer.py -> filters.py -> ranking

Vector search alone misses precise keyword/domain-term matches (exact
tech names, acronyms). BM25 alone misses semantic matches (e.g. "ML"
vs. "Machine Learning"). This module indexes into both and fuses their
results with Reciprocal-style score averaging:

    Combined Score = alpha * Vector Score + beta * BM25 Score
    where alpha + beta == 1, and both scores are normalized to [0, 1]

Vector search is powered by the existing VectorStore (Gemini embeddings
+ Pinecone). BM25 is powered by rank_bm25's BM25Okapi, built fresh from
the corpus each time index_resumes()/index_job_descriptions() is called.
"""

from typing import Any, Dict, List, Optional

from rank_bm25 import BM25Okapi

from core.vector_store import VectorStore
from schema import Resume, JobDescription
from utils import get_logger

logger = get_logger(__name__)

# Equal weighting by default — simple averaging, per the session spec.
# Callers can override alpha/beta on combine_results() to move toward
# weighted fusion later.
_DEFAULT_ALPHA = 0.5  # vector weight
_DEFAULT_BETA = 0.5  # bm25 weight


class HybridIndexer:
    """
    Indexes resumes and job descriptions into both a BM25 keyword index
    and a Pinecone vector store, and fuses search results from both.
    """

    def __init__(self):
        # VectorStore's __init__ already calls ensure_index() internally,
        # so it's ready to use immediately — no separate initialize() step.
        self.vector_store = VectorStore()

        self.bm25_resumes: Optional[BM25Okapi] = None
        self.bm25_jds: Optional[BM25Okapi] = None

        # Kept alongside the BM25 indexes so combine_results() can map
        # a corpus position back to its text + metadata.
        self.resume_texts: List[str] = []
        self.resume_metadata: List[Dict[str, Any]] = []

        self.jd_texts: List[str] = []
        self.jd_metadata: List[Dict[str, Any]] = []

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Simple whitespace tokenization on lowercased text for BM25."""
        return text.lower().split()

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_resumes(self, resumes: List[Resume]) -> bool:
        """
        Index a batch of parsed Resume objects into both BM25 and the
        vector store, so they're searchable as keywords AND as vectors.
        """
        if not resumes:
            logger.warning("index_resumes called with an empty list.")
            return False

        self.resume_texts = [r.text.lower() for r in resumes]
        self.resume_metadata = [
            {
                "role": "resume",
                "candidate_id": r.candidate_id,
                "name": r.name,
                "location": r.location,
                "skills": r.skills,
                "experience": r.experience,
            }
            for r in resumes
        ]

        try:
            tokenized = [self._tokenize(t) for t in self.resume_texts]
            self.bm25_resumes = BM25Okapi(tokenized)
        except Exception as e:
            logger.error(f"Failed to build BM25 index for resumes: {e}")
            self.bm25_resumes = None

        vector_ok = self.vector_store.add_documents(
            texts=self.resume_texts,
            metadatas=self.resume_metadata,
            ids=[r.candidate_id for r in resumes],
        )
        if not vector_ok:
            logger.warning(
                "Resumes indexed into BM25 but NOT into the vector store — "
                "search_resumes() will fall back to keyword-only results."
            )

        logger.info(
            f"Indexed {len(resumes)} resume(s) "
            f"(BM25 ready={self.bm25_resumes is not None}, vector store ok={vector_ok})."
        )
        return True

    def index_job_descriptions(self, job_descriptions: List[JobDescription]) -> bool:
        """
        Mirrors index_resumes() for job descriptions: builds a BM25
        model over JD texts and adds the same documents to the vector
        store, tagged with jd_id for traceability.
        """
        if not job_descriptions:
            logger.warning("index_job_descriptions called with an empty list.")
            return False

        self.jd_texts = [jd.text.lower() for jd in job_descriptions]
        self.jd_metadata = [
            {
                "role": "job_description",
                "jd_id": jd.jd_id,
                "title": jd.title,
                "location": jd.location,
                "required_skills": jd.required_skills,
                "optional_skills": jd.optional_skills,
                "min_experience": jd.min_experience,
            }
            for jd in job_descriptions
        ]

        try:
            tokenized = [self._tokenize(t) for t in self.jd_texts]
            self.bm25_jds = BM25Okapi(tokenized)
        except Exception as e:
            logger.error(f"Failed to build BM25 index for job descriptions: {e}")
            self.bm25_jds = None

        vector_ok = self.vector_store.add_documents(
            texts=self.jd_texts,
            metadatas=self.jd_metadata,
            ids=[jd.jd_id for jd in job_descriptions],
        )
        if not vector_ok:
            logger.warning(
                "Job descriptions indexed into BM25 but NOT into the vector store — "
                "search_job_descriptions() will fall back to keyword-only results."
            )

        logger.info(
            f"Indexed {len(job_descriptions)} job description(s) "
            f"(BM25 ready={self.bm25_jds is not None}, vector store ok={vector_ok})."
        )
        return True

    # ------------------------------------------------------------------
    # Searching
    # ------------------------------------------------------------------

    def search_resumes(
        self, query: str, top_k: int = 5, filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search over the resume corpus. `filters` (e.g.
        {"location": "San Francisco"}) is forwarded to the vector-store
        leg only — BM25 has no metadata index to filter against, so
        keyword hits are unfiltered while vector hits are constrained.

        Always scoped to role="resume", regardless of what filters the
        caller passes: resumes and job descriptions are stored in the
        SAME Pinecone index (differentiated only by this "role" field),
        so without this, the vector leg could return job descriptions
        mixed into what's supposed to be a resume-only result set —
        showing up downstream as a candidate with no candidate_id (job
        descriptions use jd_id instead) and a meaningless fit_score.
        """
        scoped_filters = {**(filters or {}), "role": "resume"}
        bm25_scores = self._bm25_scores(self.bm25_resumes, query)
        vector_results = self.vector_store.search(query, top_k=top_k, filters=scoped_filters)
        return self.combine_results(bm25_scores, vector_results, top_k=top_k, is_jd=False)

    def search_job_descriptions(
        self, query: str, top_k: int = 5, filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search over the job-description corpus. Useful for
        reverse search: given a candidate profile as the query, find
        matching open roles. See search_resumes() for how `filters` is
        applied, and why role="job_description" is always merged in
        automatically.
        """
        scoped_filters = {**(filters or {}), "role": "job_description"}
        bm25_scores = self._bm25_scores(self.bm25_jds, query)
        vector_results = self.vector_store.search(query, top_k=top_k, filters=scoped_filters)
        return self.combine_results(bm25_scores, vector_results, top_k=top_k, is_jd=True)

    def _bm25_scores(self, bm25_index: Optional[BM25Okapi], query: str) -> List[float]:
        """Tokenize the query and score it against a BM25 index. Empty if the index isn't ready."""
        if bm25_index is None:
            return []
        tokenized_query = self._tokenize(query)
        return list(bm25_index.get_scores(tokenized_query))

    # ------------------------------------------------------------------
    # Fusion
    # ------------------------------------------------------------------

    def combine_results(
        self,
        bm25_scores: List[float],
        vector_results: List[Dict[str, Any]],
        top_k: int,
        is_jd: bool,
        alpha: float = _DEFAULT_ALPHA,
        beta: float = _DEFAULT_BETA,
    ) -> List[Dict[str, Any]]:
        """
        Fuse BM25 keyword scores with vector similarity scores into a
        single ranked list.

        Combined Score = alpha * vector_score + beta * bm25_score

        BM25 raw scores are unbounded, so they're min-max normalized to
        [0, 1] before combining — Pinecone's cosine similarity scores
        are already in that range. Results are enriched with metadata
        (candidate_id/jd_id, text, etc.) and returned sorted by
        combined_score, truncated to top_k.
        """
        texts = self.jd_texts if is_jd else self.resume_texts
        metadata_list = self.jd_metadata if is_jd else self.resume_metadata
        id_key = "jd_id" if is_jd else "candidate_id"

        normalized_bm25 = self._normalize(bm25_scores)

        scored: Dict[str, Dict[str, Any]] = {}

        # Seed with BM25 hits, keyed by the doc's own id (not just corpus position).
        for idx, score in enumerate(normalized_bm25):
            if idx >= len(metadata_list):
                continue
            doc_id = metadata_list[idx].get(id_key)
            if not doc_id:
                continue
            scored[doc_id] = {
                "id": doc_id,
                "text": texts[idx],
                "metadata": metadata_list[idx],
                "bm25_score": float(score),
                "vector_score": 0.0,
            }

        # Merge in vector hits — same doc gets both scores if it appears in both.
        for result in vector_results:
            metadata = result.get("metadata", {})
            doc_id = metadata.get(id_key)
            if not doc_id:
                continue
            entry = scored.setdefault(
                doc_id,
                {
                    "id": doc_id,
                    "text": result.get("page_content", ""),
                    "metadata": metadata,
                    "bm25_score": 0.0,
                    "vector_score": 0.0,
                },
            )
            entry["vector_score"] = float(result.get("score") or 0.0)

        for entry in scored.values():
            entry["combined_score"] = alpha * entry["vector_score"] + beta * entry["bm25_score"]

        ranked = sorted(scored.values(), key=lambda e: e["combined_score"], reverse=True)
        return ranked[:top_k]

    @staticmethod
    def _normalize(scores: List[float]) -> List[float]:
        """Min-max normalize a list of scores to [0, 1]. Flat/empty input returns zeros."""
        if not scores:
            return []
        min_score, max_score = min(scores), max(scores)
        if max_score == min_score:
            return [0.0 for _ in scores]
        return [(s - min_score) / (max_score - min_score) for s in scores]

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------

    def get_index_stats(self) -> Dict[str, Any]:
        """
        Report whether BM25 and the vector store are initialized, so
        callers can tell if hybrid search is actually ready to go.
        """
        return {
            "bm25_resumes_ready": self.bm25_resumes is not None,
            "bm25_jds_ready": self.bm25_jds is not None,
            "vector_store_ready": self.vector_store.embeddings is not None,
            "resume_count": len(self.resume_texts),
            "jd_count": len(self.jd_texts),
        }


if __name__ == "__main__":
    # Quick manual smoke test:
    #   python core/hybrid_indexer.py
    indexer = HybridIndexer()
    print("Stats:", indexer.get_index_stats())