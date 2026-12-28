"""
core/search_router.py
======================
Intelligent search routing for HireFlow — the decision layer sitting on
top of everything else: VectorStore (fast similarity search),
HybridIndexer (BM25 + vector), and LLM-based reranking.

    UI / main.py -> SearchRouter.search() -> shallow_search() OR deep_search()

Not every query needs the same amount of work. A quick lookup like
"Python developer" doesn't need the full hybrid + LLM-rerank pipeline —
that's wasted latency and cost. A nuanced query like "senior accountant
with QuickBooks and tax compliance experience" benefits a lot from it.
SearchRouter decides which path to take, then runs it.

Two search modes:
    - Shallow: direct vector-only search (VectorStore), no LLM.
    - Deep: HybridIndexer (BM25 + vector) + LLM reranking.

Routing decision (route_search), in priority order:
    1. User override (search_mode="shallow"/"deep").
    2. LLM-based query-complexity classification, if the LLM is available.
    3. Heuristic fallback: word count <= 3 -> shallow, else deep.
"""

import re
from typing import Any, Dict, List, Optional

from langchain_core.runnables import RunnableBranch, RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI

from config import GEMINI_API_KEY, LLM_MODEL
from core.hybrid_indexer import HybridIndexer
from core.vector_store import VectorStore
from utils import get_logger, is_quota_error

logger = get_logger(__name__)

# Low temperature for routing: this is a classification decision
# (shallow vs. deep), not something that benefits from creative variance.
_ROUTER_TEMPERATURE = 0.1

# Queries at or below this word count skip straight to shallow search
# when the LLM is unavailable to judge complexity itself.
_SHALLOW_WORD_THRESHOLD = 3


class SearchRouter:
    """
    Decision layer that routes a query to shallow (vector-only) or deep
    (hybrid + LLM-reranked) search, and exposes both behind one public
    search() method.
    """

    def __init__(self):
        # Prepares both backends up front so routing never has to lazily
        # initialize mid-request. HybridIndexer builds its own internal
        # VectorStore for hybrid search; this second VectorStore instance
        # is what shallow_search() hits directly for a fast, LLM-free path.
        # (Two Pinecone connections to the same index — acceptable for the
        # simplicity this module is going for, per the session's KISS
        # design philosophy; consolidating them is a reasonable future
        # optimization if connection overhead becomes a concern.)
        self.hybrid_indexer = HybridIndexer()
        self.vector_store = VectorStore()

        if GEMINI_API_KEY:
            try:
                self.llm = ChatGoogleGenerativeAI(
                    model=LLM_MODEL,
                    google_api_key=GEMINI_API_KEY,
                    temperature=_ROUTER_TEMPERATURE,
                )
            except Exception as e:
                logger.error(f"Failed to initialize SearchRouter LLM: {e}")
                self.llm = None
        else:
            logger.warning(
                "GEMINI_API_KEY not set — SearchRouter will use heuristic "
                "routing and skip LLM reranking."
            )
            self.llm = None

        self.search_chain = self._build_search_chain()

    def is_available(self) -> bool:
        """Whether LLM-powered routing/reranking is usable right now."""
        return self.llm is not None

    # ------------------------------------------------------------------
    # Indexing (delegates to this router's OWN hybrid_indexer)
    # ------------------------------------------------------------------

    def index_resumes(self, resumes) -> bool:
        """
        Index resumes into this router's own HybridIndexer, so
        deep_search() can actually find them.

        This method exists because HybridIndexer's BM25 index lives
        in memory, scoped to one specific HybridIndexer instance —
        unlike Pinecone, which persists centrally regardless of which
        VectorStore object talks to it. Indexing into a DIFFERENT
        HybridIndexer than the one this router uses internally would
        leave router.deep_search() with a permanently empty BM25 index,
        even though the resumes exist in Pinecone. Always index through
        this method (or index_job_descriptions() below), never by
        constructing a separate HybridIndexer elsewhere.
        """
        return self.hybrid_indexer.index_resumes(resumes)

    def index_job_descriptions(self, job_descriptions) -> bool:
        """Mirrors index_resumes() for job descriptions — see that method's docstring for why this matters."""
        return self.hybrid_indexer.index_job_descriptions(job_descriptions)

    # ------------------------------------------------------------------
    # Shallow search
    # ------------------------------------------------------------------

    def shallow_search(self, inputs: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Fast, vector-only candidate search — no LLM involved. Falls back
        to deep_search() if the vector store isn't ready (e.g. embeddings
        client unavailable), so a routing decision of "shallow" never
        just returns nothing.
        """
        if self.vector_store.embeddings is None:
            logger.warning("Vector store not ready — falling back to deep search.")
            return self.deep_search(inputs)

        query = inputs["query"]
        top_k = inputs.get("top_k", 5)
        filters = inputs.get("filters")

        return self.vector_store.search(query, top_k=top_k, filters=filters)

    # ------------------------------------------------------------------
    # Deep search
    # ------------------------------------------------------------------

    def deep_search(self, inputs: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Full hybrid + reranking pipeline: HybridIndexer blends BM25 and
        vector results, then the LLM (if available) semantically
        reorders them against the query + optional JD context.
        """
        query = inputs["query"]
        top_k = inputs.get("top_k", 5)
        filters = inputs.get("filters")
        jd_context = inputs.get("jd_context", "")

        results = self.hybrid_indexer.search_resumes(query, top_k=top_k, filters=filters)

        if self.llm is not None and results:
            results = self.llm_rerank(results, query, jd_context, top_k)

        return results

    # ------------------------------------------------------------------
    # Routing logic
    # ------------------------------------------------------------------

    def route_search(self, inputs: Dict[str, Any]) -> str:
        """
        Decide "shallow" or "deep" for this query, in priority order:
        explicit user override, then LLM judgment, then a word-count
        heuristic.
        """
        search_mode = inputs.get("search_mode", "auto")
        if search_mode in ("shallow", "deep"):
            return search_mode

        query = inputs.get("query", "")

        if self.llm is not None:
            llm_verdict = self._classify_query_complexity(query)
            if llm_verdict is not None:
                return llm_verdict

        word_count = len(query.split())
        return "shallow" if word_count <= _SHALLOW_WORD_THRESHOLD else "deep"

    def _classify_query_complexity(self, query: str) -> Optional[str]:
        """
        Ask the LLM whether this query is SHALLOW or DEEP. Returns None
        (letting route_search fall through to the heuristic) on any
        failure or an unparseable response, rather than guessing wrong.
        """
        prompt = (
            "Classify the following recruiting search query as SHALLOW or DEEP.\n"
            "SHALLOW: a simple, single-concept query needing a quick lookup "
            "(e.g. 'Python developer').\n"
            "DEEP: a complex, multi-faceted query with several combined "
            "requirements (e.g. 'senior accountant with QuickBooks and tax "
            "compliance experience').\n\n"
            f"Query: {query}\n\n"
            "Respond with exactly one word: SHALLOW or DEEP."
        )

        try:
            response = self.llm.invoke(prompt)
            text = self._response_text(response)
        except Exception as e:
            if is_quota_error(e):
                logger.warning("API quota exceeded while classifying query complexity.")
            else:
                logger.error(f"Query complexity classification failed: {e}")
            return None

        text_upper = text.strip().upper()
        if "SHALLOW" in text_upper:
            return "shallow"
        if "DEEP" in text_upper:
            return "deep"

        logger.warning(f"Unparseable complexity classification response: {text!r}")
        return None

    @staticmethod
    def _response_text(response: Any) -> str:
        """Convert LangChain text or content-block responses to plain text."""
        content = getattr(response, "content", response)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("text") is not None:
                    parts.append(str(item["text"]))
                else:
                    parts.append(str(item))
            return "".join(parts)
        return str(content)

    # ------------------------------------------------------------------
    # RunnableBranch — the branching search pipeline
    # ------------------------------------------------------------------

    def _build_search_chain(self) -> RunnableBranch:
        """
        LangChain RunnableBranch: shallow if routed shallow, deep if
        routed deep, deep by default otherwise. This is what search()
        actually invokes.
        """
        return RunnableBranch(
            (lambda x: self.route_search(x) == "shallow", RunnableLambda(self.shallow_search)),
            (lambda x: self.route_search(x) == "deep", RunnableLambda(self.deep_search)),
            RunnableLambda(self.deep_search),  # default fallback
        )

    # ------------------------------------------------------------------
    # LLM reranking
    # ------------------------------------------------------------------

    def llm_rerank(
        self,
        results: List[Dict[str, Any]],
        query: str,
        jd_context: str,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """
        Ask the LLM to reorder `results` by relevance to `query` (and
        `jd_context`, if provided), adding a human-like judgment layer
        on top of hybrid search's keyword+vector blend. Falls back to
        the original order on any failure — reranking is an
        enhancement, never a hard requirement for search to work.
        """
        candidate_lines = []
        for i, result in enumerate(results):
            metadata = result.get("metadata", {})
            name = metadata.get("name", f"Candidate {i}")
            skills = ", ".join(metadata.get("skills") or []) or "unspecified"
            experience = metadata.get("experience", "unknown")
            candidate_lines.append(f"{i}. {name} — Skills: {skills}; Experience: {experience} years")

        candidates_block = "\n".join(candidate_lines)
        jd_block = f"\n\nJob Context:\n{jd_context}" if jd_context else ""

        prompt = (
            "You are ranking recruiting search results by relevance.\n\n"
            f"Query: {query}{jd_block}\n\n"
            f"Candidates:\n{candidates_block}\n\n"
            "Return the candidate numbers in order from most to least relevant, "
            "comma-separated (e.g. '2,0,1'). Return ONLY the numbers, nothing else."
        )

        try:
            response = self.llm.invoke(prompt)
            text = self._response_text(response)
        except Exception as e:
            if is_quota_error(e):
                logger.warning("API quota exceeded during LLM reranking — keeping original order.")
            else:
                logger.error(f"LLM reranking failed: {e} — keeping original order.")
            return results[:top_k]

        order = self._parse_rank_order(text, len(results))
        if not order:
            logger.warning("Could not parse LLM rerank order — keeping original order.")
            return results[:top_k]

        reranked = []
        for idx in order:
            entry = dict(results[idx])
            entry["llm_reranked"] = True
            reranked.append(entry)

        return reranked[:top_k]

    @staticmethod
    def _parse_rank_order(text: str, num_candidates: int) -> List[int]:
        """Extract a de-duplicated, in-range list of candidate indices from the LLM's response."""
        order = []
        seen = set()
        for match in re.findall(r"\d+", text):
            idx = int(match)
            if idx < num_candidates and idx not in seen:
                seen.add(idx)
                order.append(idx)
        return order

    # ------------------------------------------------------------------
    # Public search API
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        search_mode: str = "auto",
        jd_context: str = "",
    ) -> List[Dict[str, Any]]:
        """
        Single public entrypoint: routes, searches, and reranks in one
        call, returning results in a flat, UI-friendly shape.

        Args:
            query: the search text.
            top_k: number of results to return.
            filters: optional metadata constraints (location, skills, ...).
            search_mode: "shallow", "deep", or "auto" (let the router decide).
            jd_context: optional job-description text, used by deep
                search's LLM reranking step for extra relevance context.

        Returns:
            List of dicts: {candidate_id, name, score, metadata}.
        """
        inputs = {
            "query": query,
            "top_k": top_k,
            "filters": filters,
            "search_mode": search_mode,
            "jd_context": jd_context,
        }

        try:
            results = self.search_chain.invoke(inputs)
        except Exception as e:
            logger.error(f"Search chain failed: {e} — falling back to deep search directly.")
            results = self.deep_search(inputs)

        structured = []
        for result in results:
            metadata = result.get("metadata", {})
            # Shallow search (vector_store.search()) uses "page_content";
            # deep search (hybrid_indexer.combine_results()) uses "text" --
            # same concept, two different key names depending on which
            # path produced the result. Without checking both, "text"
            # would silently come back empty for shallow-search results,
            # and ReRanker.re_rank_candidates() needs this field to
            # actually evaluate the candidate's resume content.
            text = result.get("text", result.get("page_content", ""))
            structured.append(
                {
                    "candidate_id": metadata.get("candidate_id"),
                    "name": metadata.get("name"),
                    "score": result.get("combined_score", result.get("score")),
                    "text": text,
                    "metadata": metadata,
                }
            )

        return structured

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------

    def get_search_stats(self) -> Dict[str, Any]:
        """Report LLM, vector store, and hybrid index availability for system monitoring."""
        hybrid_stats = self.hybrid_indexer.get_index_stats()
        return {
            "llm_available": self.is_available(),
            "vector_store_ready": self.vector_store.embeddings is not None,
            "hybrid_indexer_ready": (
                hybrid_stats.get("bm25_resumes_ready", False)
                and hybrid_stats.get("vector_store_ready", False)
            ),
            "hybrid_stats": hybrid_stats,
        }


if __name__ == "__main__":
    # Quick manual smoke test:
    #   python core/search_router.py
    router = SearchRouter()
    print("Stats:", router.get_search_stats())