"""
core/filters.py
================
Candidate filtering for HireFlow.

    hybrid_indexer.py -> filters.py -> ranking/UI

Hybrid search returns "similar" candidates — filters narrow that down
to "qualified" candidates. Even with strong search, recruiters need
hard constraints enforced: must-have skills, target locations, minimum
experience. Without this layer, HireFlow would surface close matches
that aren't actually eligible for the role.

Each function takes the list of candidate dicts produced by
HybridIndexer.combine_results() (each with a "metadata" dict carrying
skills/location/experience) and returns the subset that passes.
"""

from typing import Any, Dict, List

from utils import get_logger

logger = get_logger(__name__)


def filter_by_skills(
    candidates: List[Dict[str, Any]], required_skills: List[str]
) -> List[Dict[str, Any]]:
    """
    Keep only candidates who have ALL of `required_skills`.

    Comparison is case-insensitive. A candidate with no "skills" in
    their metadata, or missing any required skill, is dropped.

    This is strict matching (all()) — "must have Python AND SQL," not
    "must have Python OR SQL." For an "at least one" filter, swap all()
    for any() below.
    """
    if not required_skills:
        return candidates

    required_lower = {skill.lower() for skill in required_skills}
    filtered = []

    for candidate in candidates:
        candidate_skills = candidate.get("metadata", {}).get("skills") or []
        candidate_skills_lower = {skill.lower() for skill in candidate_skills}

        if required_lower.issubset(candidate_skills_lower):
            filtered.append(candidate)

    logger.info(
        f"filter_by_skills: {len(filtered)}/{len(candidates)} candidates matched "
        f"required skills {sorted(required_lower)}."
    )
    return filtered


def filter_by_location(
    candidates: List[Dict[str, Any]], target_locations: List[str]
) -> List[Dict[str, Any]]:
    """
    Keep only candidates whose location matches any of `target_locations`
    as a case-insensitive substring.

    Example: target = "San Francisco" matches a candidate location of
    "San Francisco, CA". A candidate with no location on file is dropped
    (can't confirm the match either way).
    """
    if not target_locations:
        return candidates

    targets_lower = [loc.lower() for loc in target_locations]
    filtered = []

    for candidate in candidates:
        candidate_location = candidate.get("metadata", {}).get("location")
        if not candidate_location:
            continue

        candidate_location_lower = candidate_location.lower()
        if any(target in candidate_location_lower for target in targets_lower):
            filtered.append(candidate)

    logger.info(
        f"filter_by_location: {len(filtered)}/{len(candidates)} candidates matched "
        f"target locations {target_locations}."
    )
    return filtered


def filter_by_experience(
    candidates: List[Dict[str, Any]], min_experience: float
) -> List[Dict[str, Any]]:
    """
    Keep only candidates with experience >= min_experience.

    Candidates with missing/unknown experience (None) are dropped —
    experience fields are often noisy in resumes, so a fallback parser
    (regex + LLM) should populate this consistently upstream in
    parsing.py rather than this function guessing at defaults.
    """
    filtered = []

    for candidate in candidates:
        candidate_experience = candidate.get("metadata", {}).get("experience")
        if candidate_experience is None:
            continue

        if candidate_experience >= min_experience:
            filtered.append(candidate)

    logger.info(
        f"filter_by_experience: {len(filtered)}/{len(candidates)} candidates met "
        f"minimum experience of {min_experience} years."
    )
    return filtered


def apply_filters(
    candidates: List[Dict[str, Any]],
    required_skills: List[str] = None,
    target_locations: List[str] = None,
    min_experience: float = None,
) -> List[Dict[str, Any]]:
    """
    Convenience wrapper that chains all three filters in sequence,
    skipping any filter whose constraint wasn't provided. Order:
    skills -> location -> experience (cheapest/most-decisive checks first).
    """
    result = candidates

    if required_skills:
        result = filter_by_skills(result, required_skills)

    if target_locations:
        result = filter_by_location(result, target_locations)

    if min_experience is not None:
        result = filter_by_experience(result, min_experience)

    return result