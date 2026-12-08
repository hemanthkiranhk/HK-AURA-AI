
"""Natural-language query decomposition for HK AURA AI."""

from __future__ import annotations

import re
from typing import Any


COLORS = {
    "red", "blue", "green", "black", "white", "yellow",
    "orange", "pink", "purple", "brown", "gray", "grey"
}

ACTIVITIES = {
    "walking", "running", "standing", "sitting", "jumping",
    "waving", "dancing", "cycling", "driving", "crossing",
    "bending"
}

OBJECTS = {
    "person", "people", "car", "bus", "truck", "bicycle",
    "motorcycle", "handbag", "backpack", "bag", "suitcase",
    "umbrella", "phone", "laptop", "dog", "cat",
    "glasses", "sunglasses", "helmet"
}

ALIASES = {
    "people": "person",
    "man": "person",
    "woman": "person",
    "girl": "person",
    "boy": "person",
    "mobile": "phone",
    "cellphone": "phone",
    "cooling glasses": "sunglasses",
    "cooling glass": "sunglasses",
    "spectacles": "glasses",
}

VISIBLE_PERSON_TERMS = {
    "man", "woman", "girl", "boy"
}

DESCRIPTORS = (
    "red shirt",
    "blue shirt",
    "black shirt",
    "white shirt",
    "red dress",
    "blue dress",
    "long coat",
    "shorts",
)

RELATION_TERMS = (
    "next to",
    "in front of",
    "behind",
    "beside",
    "near",
    "with",
    "holding",
    "carrying",
    "following",
    "between",
)


def _clean(text: str) -> str:

    text = re.sub(
        r"[^a-z0-9\s'-]",
        " ",
        text.lower()
    )

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


def plan_query(query: str) -> dict[str, Any]:

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "Search query must be a non-empty string."
        )

    normalized = _clean(query)
    padded = f" {normalized} "

    colors = sorted(
        color
        for color in COLORS
        if f" {color} " in padded
    )

    activities = sorted(
        activity
        for activity in ACTIVITIES
        if re.search(
            rf"\b{re.escape(activity)}\b",
            normalized
        )
    )

    found_objects = []

    for term in sorted(OBJECTS, key=len, reverse=True):

        if re.search(
            rf"\b{re.escape(term)}\b",
            normalized
        ):

            canonical = ALIASES.get(term, term)

            if canonical not in found_objects:
                found_objects.append(canonical)

    visible_descriptors = []

    for term in DESCRIPTORS:

        if re.search(
            rf"\b{re.escape(term)}\b",
            normalized
        ):
            visible_descriptors.append(term)

    # Preserve wording as a visible search descriptor.
    # These terms do not establish a person's actual gender.
    visible_person_terms = [
        term
        for term in VISIBLE_PERSON_TERMS
        if re.search(
            rf"\b{term}\b",
            normalized
        )
    ]

    visible_descriptors.extend(
        visible_person_terms
    )

    relations = []

    for phrase in RELATION_TERMS:

        if re.search(
            rf"\b{re.escape(phrase)}\b",
            normalized
        ):
            relations.append(phrase)

    conditions = {
        "objects": bool(found_objects),
        "colors": bool(colors),
        "activities": bool(activities),
        "relations": bool(relations),
        "appearance": bool(visible_descriptors),
    }

    return {
        "original_query": query,
        "normalized_query": normalized,
        "requested_objects": found_objects,
        "requested_colors": colors,
        "requested_activities": activities,
        "requested_relations": relations,
        "visible_descriptors": visible_descriptors,
        "conditions": conditions,
        "verification_policy": (
            "evidence_based_with_uncertainty"
        ),
    }


def query_plan_status() -> dict[str, Any]:

    return {
        "module": "query_planner",
        "available": True,
        "capabilities": [
            "object_terms",
            "color_terms",
            "activity_terms",
            "relationship_terms",
            "visible_descriptors",
        ],
    }
    
