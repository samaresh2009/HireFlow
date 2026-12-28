"""Shared helper utility for the HireFlow RAG system."""

import logging
import re

# Load and Read PDF files
from langchain_community.document_loaders import PyPDFLoader
# Split text into chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import LOG_LEVEL


# ========================================================
# Create a logger with the specified name and log level.
# ========================================================
def get_logger(name: str) -> logging.Logger:
    """Create and configure a logger with the specified name and log level."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(LOG_LEVEL)
    return logger

logger = get_logger(__name__)


class _RecoverablePdfWarningFilter(logging.Filter):
    """Hide pypdf messages for repairs that still produce valid text."""

    _MESSAGES = {
        "incorrect startxref pointer(1)",
        "parsing for Object Streams",
    }

    def filter(self, record: logging.LogRecord) -> bool:
        return record.getMessage() not in self._MESSAGES


# ========================================================
# Clean the text by normalizing whitespace and stripping invalid characters.
# ========================================================
def clean_text(text: str) -> str:
    """Normalize whitespace and strip invalid characters from the text."""
    if not text:
        return ""
    # Collapse multple spaces, tabs and newlines into a single space.
    text = re.sub(r"\s+", " ", text)
    # Keep alphanumeric, punctuation and common symbols, drop anything else.
    text = re.sub(r"[^a-zA-Z0-9\s.,;:!?'\"()\-/@&%$#+]", "", text)
    return text.strip()

# ========================================================
# Truncate the text to a maximum length, appending '...' if truncated.
# ========================================================
def truncate_text(text: str, max_length: int) -> str:
    """Ensure text does not exceed a maximum length, appending '...' if truncated."""
    if len(text) <= max_length:
        return text
    return text[:max_length].rstrip() + "..."

# =============================================================
# Load and read the content of a PDF file into a single string.
# =============================================================
def load_pdf(file_path: str) -> str:
    """Extract all text from a PDF file using PyPDFLoader."""
    parser_logger = logging.getLogger("pypdf._reader")
    warning_filter = _RecoverablePdfWarningFilter()
    parser_logger.addFilter(warning_filter)
    try:
        loader = PyPDFLoader(file_path)
        pages = loader.load()#parses the PDF, returns langchain document
        #objects, one per page, with page_content and metadata
        return "\n".join(page.page_content for page in pages)#converting the page_contents into 
        #one big string, with newlines between pages
    except Exception as e:
        logger.error(f"Failed to load PDF at {file_path}: {e}")
        return ""
    finally:
        parser_logger.removeFilter(warning_filter)

# ============================================================
# Split text into chunks using recursive character splitting.
# ============================================================
def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Split large text into overlapping chunks using recursive character splitting."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(text)

# =====================================================================
# Detect if an exception relates to API quota or rate-limit exhaustion.
# =====================================================================
def is_quota_error(error: Exception) -> bool:
    """Detect if an exception relates to API quota or rate-limit exhaustion."""
    message = str(error).lower()
    return any(term in message for term in ["429", "quota", "rate limit"])