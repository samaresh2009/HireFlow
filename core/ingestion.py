"""
core/ingestion.py
==================
Document ingestion and preprocessing layer for HireFlow.

Responsible for:
    - Loading raw PDF files (resumes & job descriptions)
    - Cleaning / splitting text into embedding-friendly chunks
    - Attaching traceable metadata (candidate_id, jd_id, name, title, source)
    - Producing structured Resume / JobDescription objects (see schemas.py)

This is the FIRST stage of the pipeline:

    ingestion.py -> embeddings.py -> vector_store.py -> search/ranking

If ingestion silently fails or produces bad data, every downstream
module (matching, ranking, retrieval) inherits that failure — so this
module favors logging + graceful skips over hard crashes.
"""

import uuid
from pathlib import Path
from typing import List, Optional

from utils import get_logger, clean_text, load_pdf, split_text
from schema import Resume, JobDescription

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Core primitives
# ---------------------------------------------------------------------------


def _load_and_clean_pdf(file_path: str) -> Optional[str]:
    """
    Wraps utils.load_pdf() with cleaning and a None-on-failure contract.

    utils.load_pdf() already handles PyPDFLoader + page joining + error
    logging, and returns "" on failure. This wrapper adds clean_text()
    normalization and converts the "empty string" failure signal into
    None, which reads more clearly at the call sites below (`if text is
    None: skip`) than checking for falsy strings.
    """
    text = load_pdf(file_path)

    if not text:
        logger.warning(f"No extractable text found in {file_path}")
        return None

    return clean_text(text)


# ---------------------------------------------------------------------------
# Resume / Job Description loaders
# ---------------------------------------------------------------------------


def load_resumes(directory: str) -> List[Resume]:
    """
    Load every resume PDF in `directory` and return a list of Resume objects.

    Each resume gets:
        - candidate_id: a DETERMINISTIC identifier derived from the
          filename (uuid5, not a random uuid4). This matters for
          re-indexing: the same file always produces the same ID, so
          re-running ingestion on a folder that's already been indexed
          safely UPSERTS (overwrites) the same Pinecone vector instead
          of creating a duplicate entry for the same resume every time
          "index" gets clicked again.
        - name: derived from the filename as a fallback if the resume
          text itself doesn't clearly state a name
    """
    resume_dir = Path(directory)

    if not resume_dir.exists():
        logger.error(f"Resume directory not found: {directory}")
        return []

    pdf_files = sorted(resume_dir.glob("*.pdf"))
    logger.info(f"Found {len(pdf_files)} resume PDF(s) in {directory}")
    return _load_resumes_from_paths(pdf_files)


def load_resumes_from_paths(file_paths: List[Path]) -> List[Resume]:
    """
    Load ONLY the given resume PDF paths, ignoring everything else that
    might already be sitting in the same directory.

    This exists specifically for incremental uploads (e.g. a Streamlit
    "upload a few new resumes" flow): without it, the only entrypoint
    is load_resumes(directory), which re-reads and re-parses EVERY PDF
    in the folder every time — wasteful (every file gets re-sent
    through parsing.py's LLM call again, even ones already processed)
    and slow at scale, even though the deterministic candidate_id above
    means it's at least not unsafe.
    """
    logger.info(f"Loading {len(file_paths)} specific resume file(s).")
    return _load_resumes_from_paths(file_paths)


def _load_resumes_from_paths(pdf_files: List[Path]) -> List[Resume]:
    """Shared loop behind load_resumes() and load_resumes_from_paths() — see either for context."""
    resumes: List[Resume] = []

    for pdf_path in pdf_files:
        text = _load_and_clean_pdf(str(pdf_path))
        if text is None:
            logger.warning(f"Skipping unreadable resume: {pdf_path.name}")
            continue

        candidate_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, pdf_path.name))
        name = pdf_path.stem.replace("_", " ").replace("-", " ").strip()

        try:
            resume = Resume(
                candidate_id=candidate_id,
                name=name,
                text=text,
                skills=[],       # populated later by parsing.py (LLM extraction)
                experience=None, # populated later by parsing.py
            )
            resumes.append(resume)
            logger.info(f"Ingested resume: {name} ({candidate_id})")
        except Exception as e:
            logger.error(f"Failed to build Resume schema for {pdf_path.name}: {e}")

    return resumes


def load_job_descriptions(directory: str) -> List[JobDescription]:
    """
    Load every job description PDF in `directory` and return a list of
    JobDescription objects. Mirrors load_resumes(), tagging each JD with
    a jd_id and a human-readable title derived from the filename.

    jd_id uses the same deterministic uuid5-from-filename approach as
    load_resumes()'s candidate_id, for the same reason: re-indexing the
    same file safely overwrites its existing Pinecone vector instead of
    creating a duplicate.
    """
    job_descriptions: List[JobDescription] = []
    jd_dir = Path(directory)

    if not jd_dir.exists():
        logger.error(f"Job description directory not found: {directory}")
        return job_descriptions

    pdf_files = sorted(jd_dir.glob("*.pdf"))
    logger.info(f"Found {len(pdf_files)} job description PDF(s) in {directory}")

    for pdf_path in pdf_files:
        text = _load_and_clean_pdf(str(pdf_path))
        if text is None:
            logger.warning(f"Skipping unreadable job description: {pdf_path.name}")
            continue

        jd_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, pdf_path.name))
        title = pdf_path.stem.replace("_", " ").replace("-", " ").strip()

        try:
            jd = JobDescription(
                jd_id=jd_id,
                title=title,
                text=text,
                required_skills=[],   # populated later by parsing.py
                optional_skills=[],   # populated later by parsing.py
                min_experience=None,  # populated later by parsing.py
            )
            job_descriptions.append(jd)
            logger.info(f"Ingested job description: {title} ({jd_id})")
        except Exception as e:
            logger.error(f"Failed to build JobDescription schema for {pdf_path.name}: {e}")

    return job_descriptions


# ---------------------------------------------------------------------------
# OOP wrapper
# ---------------------------------------------------------------------------


class DocumentProcessor:
    """
    Thin OOP wrapper around the ingestion functions above.

    Exists so the rest of the codebase (and future extensions — .docx,
    .txt, API-based sources) can interact with ingestion through a
    single stable interface instead of importing loose functions.
    """

    def __init__(self, resume_dir: str = "data/resumes", jd_dir: str = "data/jds"):
        self.resume_dir = resume_dir
        self.jd_dir = jd_dir

    def process_resumes(self) -> List[Resume]:
        return load_resumes(self.resume_dir)

    def process_specific_resumes(self, file_paths: List[Path]) -> List[Resume]:
        """Process only the given resume file paths — see load_resumes_from_paths() for why this exists."""
        return load_resumes_from_paths(file_paths)

    def process_job_descriptions(self) -> List[JobDescription]:
        return load_job_descriptions(self.jd_dir)

    def get_chunks(self, text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
        """Convenience pass-through to utils.split_text for callers (e.g. embeddings.py)
        that need chunked text rather than the full document body."""
        return split_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def process_all(self) -> dict:
        """Run the full ingestion pass and return everything in one dict."""
        resumes = self.process_resumes()
        job_descriptions = self.process_job_descriptions()

        logger.info(
            f"Ingestion complete: {len(resumes)} resume(s), "
            f"{len(job_descriptions)} job description(s)"
        )

        return {
            "resumes": resumes,
            "job_descriptions": job_descriptions,
        }


if __name__ == "__main__":
    # Quick manual smoke test:
    #   python core/ingestion.py
    processor = DocumentProcessor()
    result = processor.process_all()
    print(f"Resumes ingested: {len(result['resumes'])}")
    print(f"Job descriptions ingested: {len(result['job_descriptions'])}")