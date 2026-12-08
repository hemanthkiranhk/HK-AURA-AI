
# ============================================================
# HK AURA AI — AURA BRAIN
# CENTRAL VISUAL INTELLIGENCE ORCHESTRATOR
# ONE VISION. ONE INTELLIGENCE.
# ============================================================

from typing import Any, Dict, List

from visual_understanding import analyze_visual_content
from aura_intelligence import understand_search_request


class AuraBrain:

    def __init__(self):
        self.system_name = "HK AURA AI"
        self.engine_name = "AURA BRAIN"
        self.version = "1.0"

    def understand_query(self, query: str) -> Dict[str, Any]:
        """Understand the user's natural-language question."""

        if not isinstance(query, str) or not query.strip():
            return {
                "valid": False,
                "error": "Please enter a question."
            }

        request = understand_search_request(query)

        return {
            "valid": True,
            "original_query": query.strip(),
            "request": request
        }

    def inspect_image(self, image) -> Dict[str, Any]:
        """Collect visual evidence from one image."""

        try:
            return analyze_visual_content(image)

        except Exception as error:
            return {
                "success": False,
                "error": str(error),
                "objects": [],
                "relationships": [],
                "summary": {}
            }

    def answer_question(self, image, query: str) -> Dict[str, Any]:
        """Answer a visual question using available evidence."""

        parsed = self.understand_query(query)

        if not parsed["valid"]:
            return parsed

        analysis = self.inspect_image(image)

        if not analysis.get("success"):
            return {
                "success": False,
                "query": query,
                "answer": "The image could not be analysed.",
                "evidence": []
            }

        detections = analysis.get("objects", [])

        evidence = [
            {
                "object": item.get(
                    "object",
                    item.get("label", "unknown")
                ),
                "confidence": item.get("confidence"),
                "box": item.get("box")
            }
            for item in detections
        ]

        detected_names = [
            item["object"] for item in evidence
        ]

        return {
            "success": True,
            "system": self.engine_name,
            "version": self.version,
            "query": query,
            "answer": (
                "Visual analysis completed. "
                "The detected objects are: "
                + (
                    ", ".join(sorted(set(detected_names)))
                    if detected_names
                    else "No supported objects were detected."
                )
            ),
            "evidence": evidence,
            "relationships": analysis.get(
                "relationships", []
            ),
            "visual_summary": analysis.get(
                "summary", {}
            ),
            "query_understanding": parsed["request"],
            "limitations": analysis.get(
                "limitations", []
            )
        }


# Shared application interface

aura_brain = AuraBrain()


def ask_aura(image, query):
    """Main function for the Streamlit application."""

    return aura_brain.answer_question(
        image=image,
        query=query
    )


def inspect_with_aura(image):
    """Run visual inspection without a question."""

    return aura_brain.inspect_image(image)
      
