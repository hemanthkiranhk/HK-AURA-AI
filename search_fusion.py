
"""Evidence-aware candidate ranking for HK AURA AI."""

from __future__ import annotations

from typing import Any, Iterable


def _number(value, default=0.0):

    try:
        result = float(value)

        if result != result or abs(result) == float("inf"):
            return default

        return result

    except (TypeError, ValueError):
        return default


def _clamp(value):

    return max(0.0, min(1.0, value))


def fuse_candidate(
    candidate: dict[str, Any],
    weights: dict[str, float] | None = None
):

    if not isinstance(candidate, dict):
        raise TypeError("Each candidate must be a dictionary.")

    weights = weights or {
        "semantic": 0.35,
        "object": 0.25,
        "attribute": 0.15,
        "activity": 0.15,
        "relationship": 0.10,
    }

    evidence = {}

    semantic = candidate.get("similarity")

    if semantic is not None:

        # CLIP cosine similarity is mapped from [-1, 1]
        # to [0, 1] for ranking only.
        evidence["semantic"] = _clamp(
            (_number(semantic) + 1.0) / 2.0
        )

    for key in (
        "object",
        "attribute",
        "activity",
        "relationship",
    ):

        report = candidate.get(
            f"{key}_evidence"
        )

       if (
    isinstance(report, dict)
    and report.get("available") is True
):

    score = report.get("score")

    if score is not None:

        parsed_score = _number(
            score,
            default=None,
        )

        if parsed_score is not None:
            evidence[key] = _clamp(
                parsed_score
            ) 

    active_weight = sum(
        max(0.0, _number(weights.get(key)))
        for key in evidence
    )

    if active_weight:

        score = sum(
            max(0.0, _number(weights.get(key))) * value
            for key, value in evidence.items()
        ) / active_weight

    else:
        score = 0.0

    required = candidate.get("required_conditions") or []
    confirmed = candidate.get("confirmed_conditions") or []

    required_set = set(map(str, required))
    confirmed_set = set(map(str, confirmed))

    condition_coverage = None

    if required_set:

        condition_coverage = (
            len(required_set & confirmed_set)
            / len(required_set)
        )

    if required_set and required_set <= confirmed_set:
    status = "verified_conditions"

elif confirmed_set:
    status = "partial_evidence"

elif any(
    key != "semantic"
    for key in evidence
):
    status = "evidence_checked"

elif "semantic" in evidence:
    status = "semantic_candidate"

else:
    status = "insufficient_evidence"

    result = dict(candidate)

    result.update({
        "fused_score": round(score, 5),
        "evidence_components": evidence,
        "condition_coverage": (
            round(condition_coverage, 4)
            if condition_coverage is not None
            else None
        ),
        "verification_status": status,
        "score_type": "evidence_weighted_ranking_not_probability",
    })

    return result


def rank_candidates(
    candidates: Iterable[dict[str, Any]],
    limit: int | None = None
):

    ranked = [
        fuse_candidate(candidate)
        for candidate in candidates
    ]

    ranked.sort(
        key=lambda item: item["fused_score"],
        reverse=True
    )

    if limit is not None:

        if int(limit) < 1:
            raise ValueError("limit must be at least 1.")

        ranked = ranked[:int(limit)]

    return ranked
      
