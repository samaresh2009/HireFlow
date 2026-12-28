"""Embeddings wrapper for HireFlow — Google Generative AI embeddings with quota-error handling."""

import asyncio

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import GEMINI_API_KEY
from utils import get_logger, is_quota_error

logger = get_logger(__name__)

# =============================================================
# Create embeddings with quota error handling and fallback. 
# =============================================================
def get_embeddings():
    """Create embeddings with quota error handling.

    Returns None if embeddings cannot be created (quota exhaustion or other
    errors), allowing downstream modules to fall back gracefully instead of
    crashing the whole pipeline.
    """
    try:
        # Streamlit runs callbacks in worker threads that may not have an
        # event loop yet — the underlying async client needs one to exist.
        try:
            asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        return GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001",
            google_api_key=GEMINI_API_KEY,
        )
    except Exception as e:
        if is_quota_error(e):
            logger.warning("API quota exceeded. Vector search disabled.")
        else:
            logger.error(f"Embeddings failed: {e}")
        return None
    