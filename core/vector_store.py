"""
core/vector_store.py
=====================
Pinecone-backed vector store for HireFlow.

This is the persistence + retrieval layer that sits between embeddings
and search:

    ingestion.py -> embeddings.py -> vector_store.py -> search/ranking

Without this module, embeddings would only ever live in memory and
vanish on every restart. VectorStore is responsible for:

    - Creating / validating the Pinecone index (self-healing on
      dimension or metric mismatch)
    - Upserting resume/JD chunks with traceable metadata
    - Similarity search, with optional structured filters
    - Reporting index stats so ingestion runs can be verified
"""

import time
from typing import Any, Dict, List, Optional

from pinecone import Pinecone, ServerlessSpec

from config import PINECONE_API_KEY, PINECONE_INDEX_NAME, PINECONE_DIMENSION, PINECONE_METRIC
from embeddings import get_embeddings
from utils import get_logger, is_quota_error

logger = get_logger(__name__)

# Pinecone serverless deployment target — no infra to manage, but the
# region/cloud combo has to be picked up front.
_CLOUD = "aws"
_REGION = "us-east-1"

# Cold-start grace period after creating/recreating an index, before
# Pinecone will accept writes.
_INDEX_READY_POLL_SECONDS = 2


class VectorStore:
    """
    Thin wrapper around a single Pinecone index, scoped to HireFlow's
    resume + job-description embeddings.
    """

    def __init__(
        self,
        index_name: str = PINECONE_INDEX_NAME,
        dimension: int = PINECONE_DIMENSION,
        metric: str = PINECONE_METRIC,
    ):
        self.index_name = index_name
        self.dimension = dimension
        self.metric = metric

        self.pc = Pinecone(api_key=PINECONE_API_KEY)
        self.embeddings = get_embeddings()  # may be None if quota/auth failed

        if self.embeddings is None:
            logger.warning(
                "Embeddings client unavailable — vector search will be disabled "
                "until a valid embeddings client can be created."
            )

        self.ensure_index()
        self.index = self.pc.Index(self.index_name)

    # ------------------------------------------------------------------
    # Index lifecycle
    # ------------------------------------------------------------------

    def ensure_index(self) -> None:
        """
        Guarantee that `self.index_name` exists in Pinecone with the
        correct dimension + metric.

        - If the index exists but its config doesn't match what this
          codebase expects, it's deleted and recreated (self-healing —
          dimension mismatches are one of the most common vector-DB bugs).
        - If it doesn't exist at all, it's created from scratch.
        """
        existing_names = self.pc.list_indexes().names()

        if self.index_name in existing_names:
            description = self.pc.describe_index(self.index_name)
            current_dimension = description.dimension
            current_metric = description.metric

            if current_dimension != self.dimension or current_metric != self.metric:
                logger.warning(
                    f"Index '{self.index_name}' config mismatch "
                    f"(found dimension={current_dimension}, metric={current_metric}; "
                    f"expected dimension={self.dimension}, metric={self.metric}). "
                    f"Recreating index."
                )
                self.pc.delete_index(self.index_name)
                self._create_index()
            else:
                logger.info(f"Index '{self.index_name}' already exists and matches config.")
        else:
            logger.info(f"Index '{self.index_name}' not found. Creating new index.")
            self._create_index()

    def _create_index(self) -> None:
        """Create the Pinecone index and wait for it to become ready (cold start)."""
        self.pc.create_index(
            name=self.index_name,
            dimension=self.dimension,
            metric=self.metric,
            spec=ServerlessSpec(cloud=_CLOUD, region=_REGION),
        )

        while not self.pc.describe_index(self.index_name).status.get("ready", False):
            logger.info(f"Waiting for index '{self.index_name}' to become ready...")
            time.sleep(_INDEX_READY_POLL_SECONDS)

        logger.info(f"Index '{self.index_name}' is ready.")

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def add_documents(
        self,
        texts: List[str],
        metadatas: List[Dict[str, Any]],
        ids: List[str],
    ) -> bool:
        """
        Embed and upsert a batch of text chunks into the index.

        Args:
            texts: raw text chunks (e.g. resume/JD chunks from
                DocumentProcessor.get_chunks()).
            metadatas: one metadata dict per chunk. Should carry at
                minimum {"role": "resume" | "job_description",
                "candidate_id" or "jd_id": ...} so results are always
                traceable back to their source PDF.
            ids: one unique vector id per chunk.

        Returns:
            True on success, False if embeddings are unavailable or the
            upsert failed (logged either way — never raises).
        """
        if self.embeddings is None:
            logger.error("Cannot add documents — embeddings client is unavailable.")
            return False

        if not (len(texts) == len(metadatas) == len(ids)):
            logger.error("texts, metadatas, and ids must be the same length.")
            return False

        if not texts:
            logger.warning("add_documents called with an empty batch — nothing to do.")
            return True

        try:
            vectors = self.embeddings.embed_documents(texts)
        except Exception as e:
            if is_quota_error(e):
                logger.warning("API quota exceeded while embedding documents. Skipping upsert.")
            else:
                logger.error(f"Failed to embed documents: {e}")
            return False

        upsert_payload = []
        for vector_id, vector, text, metadata in zip(ids, vectors, texts, metadatas):
            payload_metadata = dict(metadata)
            payload_metadata["page_content"] = text  # keep the snippet retrievable at query time
            upsert_payload.append(
                {"id": vector_id, "values": vector, "metadata": payload_metadata}
            )

        try:
            self.index.upsert(vectors=upsert_payload)
            logger.info(f"Upserted {len(upsert_payload)} vector(s) into '{self.index_name}'.")
            return True
        except Exception as e:
            logger.error(f"Failed to upsert vectors: {e}")
            return False

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Embed `query` and run a similarity search against the index.

        Args:
            query: natural-language search text (e.g. "Python developer
                with 5+ years experience in San Francisco").
            top_k: number of results to return.
            filters: optional simple dict of metadata constraints, e.g.
                {"location": "San Francisco", "skills": "Python"}.
                Converted to Pinecone's filter syntax via
                _convert_filters(). Omit for broad, unfiltered recall.

        Returns:
            List of dicts with "page_content", "metadata", and "score"
            (closer to 1.0 = more similar). Empty list on failure.
        """
        if self.embeddings is None:
            logger.error("Cannot search — embeddings client is unavailable.")
            return []

        try:
            query_vector = self.embeddings.embed_query(query)
        except Exception as e:
            if is_quota_error(e):
                logger.warning("API quota exceeded while embedding query.")
            else:
                logger.error(f"Failed to embed query: {e}")
            return []

        pinecone_filter = self._convert_filters(filters) if filters else None

        try:
            response = self.index.query(
                vector=query_vector,
                top_k=top_k,
                filter=pinecone_filter,
                include_metadata=True,
            )
        except Exception as e:
            logger.error(f"Pinecone query failed: {e}")
            return []

        results = []
        for match in response.get("matches", []):
            metadata = dict(match.get("metadata", {}))
            results.append(
                {
                    "page_content": metadata.pop("page_content", ""),
                    "metadata": metadata,
                    "score": match.get("score"),
                }
            )

        return results

    @staticmethod
    def _convert_filters(filters: Dict[str, Any]) -> Dict[str, Any]:
        """
        Translate a plain Python dict of constraints into Pinecone's
        filter syntax.

        Real hiring queries often carry structured constraints
        (location, required skills, experience range) — this keeps
        callers from having to know Pinecone's `$eq` / `$in` operators.

            {"location": "San Francisco"}      -> {"location": {"$eq": "San Francisco"}}
            {"skills": ["Python", "SQL"]}      -> {"skills": {"$in": ["Python", "SQL"]}}
        """
        pinecone_filter: Dict[str, Any] = {}
        for key, value in filters.items():
            if isinstance(value, (list, tuple, set)):
                pinecone_filter[key] = {"$in": list(value)}
            else:
                pinecone_filter[key] = {"$eq": value}
        return pinecone_filter

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------

    def get_stats(self) -> Dict[str, Any]:
        """
        Return index-level stats (vector count, dimension, metric) so
        ingestion runs can be sanity-checked — e.g. after adding 20
        resumes, total_vector_count should reflect the change.
        """
        try:
            stats = self.index.describe_index_stats()
            return {
                "total_vector_count": stats.get("total_vector_count"),
                "dimension": stats.get("dimension"),
                "metric": self.metric,
            }
        except Exception as e:
            logger.error(f"Failed to fetch index stats: {e}")
            return {}


if __name__ == "__main__":
    # Quick manual smoke test:
    #   python core/vector_store.py
    store = VectorStore()
    print("Stats:", store.get_stats())