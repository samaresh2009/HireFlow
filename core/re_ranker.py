"""
core/re_ranker.py
==================
LLM-powered re-ranking for HireFlow.

    hybrid_indexer.py -> filters.py -> re_ranker.py -> UI

Hybrid search + filters narrow candidates down to a plausible shortlist,
but "keyword/vector similar" is not the same as "actually a good fit."
ReRanker turns that shortlist into semantic fit scores by having an LLM
read each resume against the job description in context — catching
things pure search can't, like "has Python" vs. "is actually a senior
ML engineer."

Two evaluation paths:
    1. LLM-powered evaluation (Google Gemini via LangChain) — nuanced,
       context-aware analysis.
    2. Rule-based fallback (simple_evaluation) — guarantees the system
       still produces usable rankings even without LLM access.
"""

import re
from typing import Any, Dict, List, Optional, Union

from langchain_google_genai import ChatGoogleGenerativeAI

from config import GEMINI_API_KEY, LLM_MODEL
from schema import Resume, JobDescription, CandidateEvaluation
from utils import get_logger, is_quota_error

logger = get_logger(__name__)

# Moderate temperature: some interpretive judgment is wanted (this isn't
# strict schema extraction like parsing.py's 0.1), but wild variation in
# fit scoring between runs would make results hard to trust.
_RERANKER_TEMPERATURE = 0.3

# Weights for the rule-based fallback's heuristic fit_score.
_FALLBACK_SKILLS_WEIGHT = 0.6
_FALLBACK_EXPERIENCE_WEIGHT = 0.4


class ReRanker:
    """
    Evaluates and re-ranks candidates against a job description, using
    an LLM when available and a deterministic rule-based fallback when
    it isn't.
    """

    def __init__(self):
        if GEMINI_API_KEY:
            try:
                self.llm = ChatGoogleGenerativeAI(
                    model=LLM_MODEL,
                    google_api_key=GEMINI_API_KEY,
                    temperature=_RERANKER_TEMPERATURE,
                )
            except Exception as e:
                logger.error(f"Failed to initialize ReRanker LLM: {e}")
                self.llm = None
        else:
            logger.warning("GEMINI_API_KEY not set — ReRanker will use rule-based fallback only.")
            self.llm = None

    def is_available(self) -> bool:
        """Whether LLM-powered evaluation is usable right now."""
        return self.llm is not None

    # ------------------------------------------------------------------
    # Core evaluation
    # ------------------------------------------------------------------

    def evaluate_candidate(self, resume: Resume, jd: JobDescription) -> CandidateEvaluation:
        """
        Evaluate a single candidate against a single job description.

        Tries LLM-powered evaluation first; falls back to
        simple_evaluation() if the LLM is unavailable or the call fails
        (quota exhaustion, malformed output, etc.) — this method never
        raises.
        """
        if self.llm is None:
            return self.simple_evaluation(resume, jd)

        prompt = self._build_prompt(resume, jd)

        try:
            response = self.llm.invoke(prompt)
            response_text = self._response_text(response)
        except Exception as e:
            if is_quota_error(e):
                logger.warning(
                    f"API quota exceeded while evaluating candidate {resume.candidate_id}. "
                    f"Falling back to rule-based evaluation."
                )
            else:
                logger.error(
                    f"LLM evaluation failed for candidate {resume.candidate_id}: {e}. "
                    f"Falling back to rule-based evaluation."
                )
            return self.simple_evaluation(resume, jd)

        strengths = self.extract_section(response_text, "Strengths")
        gaps = self.extract_section(response_text, "Gaps")
        risks = self.extract_section(response_text, "Risks")
        summary = self.extract_summary(response_text)
        fit_score = self._extract_fit_score(response_text, resume, jd)

        return CandidateEvaluation(
            candidate_id=resume.candidate_id,
            fit_score=fit_score,
            strengths=strengths,
            gaps=gaps,
            risks=risks,
            summary=summary or f"LLM evaluation of {resume.name} against {jd.title}.",
            evidence={"raw_llm_response": response_text},
        )

    @staticmethod
    def _build_prompt(resume: Resume, jd: JobDescription) -> str:
        """
        Structured prompt asking the LLM to evaluate one resume against
        one job description in clearly labeled sections, so
        extract_section()/extract_summary() can parse it reliably even
        with minor formatting drift.
        """
        return (
            "You are an expert technical recruiter. Evaluate how well the "
            "following candidate fits the job description below.\n\n"
            f"Job Description ({jd.title}):\n{jd.text}\n\n"
            f"Candidate Resume ({resume.name}):\n{resume.text}\n\n"
            "Respond using exactly these labeled sections:\n\n"
            "Fit Score: <a single integer from 0 to 100>\n"
            "Strengths:\n- <bullet point>\n- <bullet point>\n"
            "Gaps:\n- <bullet point>\n- <bullet point>\n"
            "Risks:\n- <bullet point (job hopping, irrelevant skills, etc.), "
            "or 'None identified'>\n"
            "Summary:\n<2-3 sentence plain-text summary of overall fit>\n"
        )

    # ------------------------------------------------------------------
    # LLM response parsing
    # ------------------------------------------------------------------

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

    @staticmethod
    def extract_section(text: str, section_name: str) -> List[str]:
        """
        Pull the bullet points listed under a labeled section (e.g.
        "Strengths:") out of the LLM's free-text response.

        Deliberately forgiving of formatting drift: matches the section
        header case-insensitively, accepts '-', '*', or bare-line
        bullets, and stops at the next recognized section header (or
        end of text).
        """
        section_headers = ["fit score", "strengths", "gaps", "risks", "summary"]
        pattern = rf"{re.escape(section_name)}\s*:?\s*\n?(.*?)(?=\n\s*(?:{'|'.join(section_headers)})\s*:|\Z)"
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)

        if not match:
            return []

        block = match.group(1).strip()
        if not block:
            return []

        items = []
        for line in block.splitlines():
            cleaned = line.strip().lstrip("-*•").strip()
            if cleaned and cleaned.lower() not in ("none", "none identified", "n/a"):
                items.append(cleaned)

        return items

    @staticmethod
    def extract_summary(text: str) -> str:
        """Pull the plain-text "Summary:" section out of the LLM's response."""
        match = re.search(r"summary\s*:?\s*\n?(.*)", text, re.IGNORECASE | re.DOTALL)
        if not match:
            return ""
        return match.group(1).strip()

    def _extract_fit_score(self, text: str, resume: Resume, jd: JobDescription) -> int:
        """
        Parse the "Fit Score: N" line the prompt requested. If the LLM
        didn't include a parseable score, fall back to the same
        heuristic formula simple_evaluation() uses, so a fit_score is
        always returned rather than defaulting to an arbitrary number.
        """
        match = re.search(r"fit score\s*:?\s*(\d{1,3})", text, re.IGNORECASE)
        if match:
            score = int(match.group(1))
            return max(0, min(100, score))

        logger.warning(
            f"Could not parse a Fit Score from LLM output for candidate "
            f"{resume.candidate_id} — falling back to heuristic scoring."
        )
        return self._heuristic_fit_score(resume, jd)

    # ------------------------------------------------------------------
    # Rule-based fallback
    # ------------------------------------------------------------------

    def simple_evaluation(self, resume: Resume, jd: JobDescription) -> CandidateEvaluation:
        """
        Deterministic, rule-based evaluation used when the LLM is
        unavailable. Checks experience against jd.min_experience and
        skills overlap against jd's required + optional skills, and
        combines them into a weighted fit_score.

        Provides strengths (matched skills) and gaps (missing required
        skills), but — unlike the LLM path — no nuanced risk analysis
        or free-text summary, since those require semantic judgment a
        rule-based approach can't reliably produce.
        """
        fit_score = self._heuristic_fit_score(resume, jd)

        candidate_skills_lower = {s.lower() for s in (resume.skills or [])}
        required_lower = {s.lower() for s in (jd.required_skills or [])}
        optional_lower = {s.lower() for s in (jd.optional_skills or [])}

        matched_required = candidate_skills_lower & required_lower
        matched_optional = candidate_skills_lower & optional_lower
        missing_required = required_lower - candidate_skills_lower

        strengths = [f"Has required skill: {skill}" for skill in sorted(matched_required)]
        strengths += [f"Has bonus skill: {skill}" for skill in sorted(matched_optional)]

        gaps = [f"Missing required skill: {skill}" for skill in sorted(missing_required)]

        if jd.min_experience is not None and resume.experience is not None:
            if resume.experience < jd.min_experience:
                gaps.append(
                    f"Has {resume.experience} year(s) experience; "
                    f"role requires {jd.min_experience}+"
                )
            else:
                strengths.append(
                    f"Meets experience requirement ({resume.experience} years)"
                )

        return CandidateEvaluation(
            candidate_id=resume.candidate_id,
            fit_score=fit_score,
            strengths=strengths or ["No specific skill matches identified."],
            gaps=gaps or ["No obvious gaps identified from structured fields."],
            risks=[],  # rule-based mode can't reliably infer nuanced risks
            summary=(
                f"Rule-based evaluation: {len(matched_required)}/{len(required_lower) or 1} "
                f"required skills matched."
            ),
            evidence={"parsing_method": "rule_based_fallback"},
        )

    @staticmethod
    def _heuristic_fit_score(resume: Resume, jd: JobDescription) -> int:
        """
        Weighted heuristic combining skills overlap and experience
        match into a single 0-100 fit_score. Used both as the fallback
        scoring formula and as the fallback when the LLM's response
        doesn't include a parseable Fit Score line.
        """
        required_lower = {s.lower() for s in (jd.required_skills or [])}
        candidate_skills_lower = {s.lower() for s in (resume.skills or [])}

        if required_lower:
            skills_ratio = len(required_lower & candidate_skills_lower) / len(required_lower)
        else:
            skills_ratio = 1.0  # no required skills specified -> don't penalize

        if jd.min_experience is not None and jd.min_experience > 0:
            if resume.experience is None:
                experience_ratio = 0.0
            else:
                experience_ratio = min(resume.experience / jd.min_experience, 1.0)
        else:
            experience_ratio = 1.0  # no minimum specified -> don't penalize

        score = (
            skills_ratio * _FALLBACK_SKILLS_WEIGHT
            + experience_ratio * _FALLBACK_EXPERIENCE_WEIGHT
        ) * 100

        return int(round(max(0, min(100, score))))

    # ------------------------------------------------------------------
    # Batch re-ranking
    # ------------------------------------------------------------------

    def re_rank_candidates(
        self,
        candidates: List[Union[Resume, Dict[str, Any]]],
        jd: JobDescription,
    ) -> List[CandidateEvaluation]:
        """
        Evaluate a batch of candidates (Resume objects OR plain dicts,
        e.g. from HybridIndexer.combine_results()) against a single job
        description, and return them sorted by fit_score, highest first.

        Dicts are normalized into Resume objects first so downstream
        logic only ever deals with one shape.
        """
        evaluations: List[CandidateEvaluation] = []

        for candidate in candidates:
            resume = self._normalize_to_resume(candidate)
            if resume is None:
                logger.warning(f"Skipping candidate that could not be normalized to Resume: {candidate}")
                continue

            evaluation = self.evaluate_candidate(resume, jd)
            evaluations.append(evaluation)

        evaluations.sort(key=lambda e: e.fit_score, reverse=True)
        return evaluations

    @staticmethod
    def _normalize_to_resume(candidate: Union[Resume, Dict[str, Any]]) -> Optional[Resume]:
        """Coerce a candidate dict (e.g. from combine_results()) or an already-built Resume into a Resume."""
        if isinstance(candidate, Resume):
            return candidate

        if isinstance(candidate, dict):
            metadata = candidate.get("metadata", candidate)
            try:
                return Resume(
                    candidate_id=metadata.get("candidate_id", ""),
                    name=metadata.get("name", "Unknown"),
                    email=metadata.get("email"),
                    phone=metadata.get("phone"),
                    location=metadata.get("location"),
                    text=candidate.get("text", ""),
                    skills=metadata.get("skills", []) or [],
                    experience=metadata.get("experience"),
                )
            except Exception as e:
                logger.error(f"Failed to normalize candidate dict into Resume: {e}")
                return None

        return None


if __name__ == "__main__":
    # Quick manual smoke test (uses the rule-based fallback if no API key is set):
    #   python core/re_ranker.py
    sample_resume = Resume(
        candidate_id="test-1",
        name="Jane Doe",
        text="Experienced Python and SQL developer with 5 years in data engineering.",
        skills=["Python", "SQL", "Airflow"],
        experience=5,
    )
    sample_jd = JobDescription(
        jd_id="jd-1",
        title="Senior Data Engineer",
        text="Looking for a senior data engineer with Python, SQL, and Airflow experience.",
        required_skills=["Python", "SQL", "Airflow"],
        optional_skills=["Kafka"],
        min_experience=4,
    )

    reranker = ReRanker()
    result = reranker.evaluate_candidate(sample_resume, sample_jd)
    print(result)