"""
core/parsing.py
================
LLM-based structured parsing for HireFlow.

This is where the system stops being a database wrapper and starts
doing intelligence: raw resume/JD text goes in, schema-validated
structured data (Resume / JobDescription) comes out.

    ingestion.py -> parsing.py -> embeddings.py -> vector_store.py

This is "contract-first AI": rather than hoping the LLM returns usable
structured data, the LLM is bound to a Pydantic schema via
PydanticOutputParser and explicitly instructed to conform to it.
Without this module, HireFlow would just be keyword search over raw
text — not useful for real-world hiring, where recruiters need
structured fields (skills, experience, location) to filter and rank on.
"""

from typing import Any, Dict, Optional

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from config import GEMINI_API_KEY, LLM_MODEL, MAX_TEXT_LENGTH
from schema import Resume, JobDescription
from utils import get_logger, clean_text, truncate_text, is_quota_error

logger = get_logger(__name__)

# Low temperature -> consistent, non-random structured output rather
# than creative variation between identical parsing runs.
_PARSER_TEMPERATURE = 0.1


def _build_llm() -> ChatGoogleGenerativeAI:
    """Shared LLM factory so both parsers stay configured identically."""
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=GEMINI_API_KEY,
        temperature=_PARSER_TEMPERATURE,
    )


class ResumeParser:
    """Parses raw resume text into a schema-validated Resume object."""

    def __init__(self):
        self.llm = _build_llm()
        self.output_parser = PydanticOutputParser(pydantic_object=Resume)
        self.prompt = PromptTemplate(
            template=(
                "You are an expert resume parser. Given the following resume "
                "text, extract structured information.\n\n"
                "Resume Text:\n{resume_text}\n\n"
                "{format_instructions}\n\n"
                "Return a valid JSON object that matches the Resume schema exactly."
            ),
            input_variables=["resume_text"],
            partial_variables={
                "format_instructions": self.output_parser.get_format_instructions()
            },
        )
        self.chain = self.prompt | self.llm | self.output_parser

    def parse_resume(self, text: str, candidate_id: str) -> Optional[Dict[str, Any]]:
        """
        Parse raw resume text into structured fields.

        Text is cleaned (utils.clean_text) and truncated to
        MAX_TEXT_LENGTH (utils.truncate_text) before hitting the LLM,
        since long resumes can exceed token limits.

        Returns a dict containing:
            - every Resume schema field (skills, experience, email, ...)
            - candidate_id: overwritten with the caller's ID for
              traceability back to the source PDF, regardless of what
              the LLM inferred
            - raw_text: the cleaned/truncated text that was actually
              parsed, kept for auditing and debugging
            - parsing_method: provenance tag ("llm"), future-proofing
              for alternative parser backends later

        Returns None on failure (quota exhaustion, malformed LLM
        output, etc.) so callers can skip and continue a batch run
        instead of crashing it.
        """
        cleaned = clean_text(text)
        truncated = truncate_text(cleaned, max_length=MAX_TEXT_LENGTH)

        try:
            result: Resume = self.chain.invoke({"resume_text": truncated})
        except Exception as e:
            if is_quota_error(e):
                logger.warning(f"API quota exceeded while parsing resume {candidate_id}.")
            else:
                logger.error(f"Failed to parse resume {candidate_id}: {e}")
            return None

        parsed = result.model_dump()
        parsed["candidate_id"] = candidate_id
        parsed["raw_text"] = truncated
        parsed["parsing_method"] = "llm"
        return parsed


class JobParser:
    """Parses raw job description text into a schema-validated JobDescription object."""

    def __init__(self):
        self.llm = _build_llm()
        self.output_parser = PydanticOutputParser(pydantic_object=JobDescription)
        self.prompt = PromptTemplate(
            template=(
                "You are an expert job description parser. Given the following "
                "job posting text, extract structured information.\n\n"
                "Job Description Text:\n{jd_text}\n\n"
                "{format_instructions}\n\n"
                "Return a valid JSON object that matches the JobDescription schema exactly."
            ),
            input_variables=["jd_text"],
            partial_variables={
                "format_instructions": self.output_parser.get_format_instructions()
            },
        )
        self.chain = self.prompt | self.llm | self.output_parser

    def parse_job_description(self, text: str, jd_id: str) -> Optional[Dict[str, Any]]:
        """
        Parse raw job description text into structured fields.

        Mirrors ResumeParser.parse_resume, but tags jd_id instead of
        candidate_id. Job postings vary wildly in style (verbose prose
        vs. bare bullet points) — the LLM-based approach extracts a
        "Skills" field reliably even when it's buried in prose, which a
        regex-only parser would miss.

        Returns None on failure.
        """
        cleaned = clean_text(text)
        truncated = truncate_text(cleaned, max_length=MAX_TEXT_LENGTH)

        try:
            result: JobDescription = self.chain.invoke({"jd_text": truncated})
        except Exception as e:
            if is_quota_error(e):
                logger.warning(f"API quota exceeded while parsing job description {jd_id}.")
            else:
                logger.error(f"Failed to parse job description {jd_id}: {e}")
            return None

        parsed = result.model_dump()
        parsed["jd_id"] = jd_id
        parsed["raw_text"] = truncated
        parsed["parsing_method"] = "llm"
        return parsed


if __name__ == "__main__":
    # Quick manual smoke test:
    #   python core/parsing.py
    sample_resume_text = (
        "Jane Doe. jane.doe@example.com. 5 years experience in Python, "
        "SQL, and machine learning. Based in San Francisco, CA."
    )
    resume_parser = ResumeParser()
    parsed_resume = resume_parser.parse_resume(sample_resume_text, candidate_id="test-candidate-1")
    print("Parsed resume:", parsed_resume)