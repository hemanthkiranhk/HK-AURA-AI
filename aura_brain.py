
# ============================================================
# HK HYPERTECH — AURA AI
# AURA BRAIN 2.0
# UNIFIED VISUAL INTELLIGENCE ORCHESTRATOR
# ONE VISION. ONE INTELLIGENCE.
# ============================================================

from typing import Any, Dict, List

from visual_understanding import analyze_visual_content

from aura_intelligence import (
    understand_search_request,
    evaluate_object_evidence
)


# ============================================================
# AURA BRAIN
# ============================================================

class AuraBrain:

    def __init__(self):

        self.system_name = "HK HYPERTECH — AURA AI"

        self.engine_name = "AURA BRAIN"

        self.version = "2.0"

        self.capabilities = [
            "natural_language_understanding",
            "object_detection",
            "visual_evidence_analysis",
            "spatial_relationship_analysis",
            "visual_metadata",
            "query_condition_extraction",
            "verification_status"
        ]

    # ========================================================
    # QUERY UNDERSTANDING
    # ========================================================

    def understand_query(
        self,
        query: str
    ) -> Dict[str, Any]:

        if not isinstance(query, str) or not query.strip():

            return {
                "valid": False,
                "error": "Please enter a question."
            }

        try:

            request = understand_search_request(query)

            return {

                "valid": True,

                "original_query": query.strip(),

                "request": request,

                "query_type": request.get(
                    "query_type",
                    "general_visual_search"
                ),

                "conditions": {

                    "objects": request.get(
                        "requested_objects", []
                    ),

                    "activities": request.get(
                        "requested_activities", []
                    ),

                    "attributes": request.get(
                        "requested_attributes", []
                    ),

                    "relationships": request.get(
                        "requested_relations", []
                    )

                }

            }

        except Exception as error:

            return {
                "valid": False,
                "error": str(error)
            }

    # ========================================================
    # IMAGE INSPECTION
    # ========================================================

    def inspect_image(
        self,
        image: Any
    ) -> Dict[str, Any]:

        if image is None:

            return {
                "success": False,
                "error": "No image was provided.",
                "objects": [],
                "relationships": [],
                "summary": {}
            }

        try:

            analysis = analyze_visual_content(image)

            if not isinstance(analysis, dict):

                raise TypeError(
                    "Visual engine returned an invalid response."
                )

            return analysis

        except Exception as error:

            return {

                "success": False,

                "error": str(error),

                "objects": [],

                "relationships": [],

                "summary": {},

                "limitations": [
                    "Visual inspection failed."
                ]

            }

    # ========================================================
    # NORMALIZE DETECTIONS
    # ========================================================

    @staticmethod
    def normalize_detections(
        detections: Any
    ) -> List[Dict[str, Any]]:

        if not isinstance(detections, list):
            return []

        normalized = []

        for item in detections:

            if not isinstance(item, dict):
                continue

            label = item.get(
                "object",
                item.get(
                    "label",
                    item.get("name", "unknown")
                )
            )

            if not label:
                label = "unknown"

            try:

                confidence = float(
                    item.get("confidence", 0.0)
                )

            except (TypeError, ValueError):

                confidence = None

            normalized.append({

                "object": str(label).strip().lower(),

                "confidence": confidence,

                "box": item.get("box")

            })

        return normalized

    # ========================================================
    # QUERY EVIDENCE EVALUATION
    # ========================================================

    def evaluate_query(
        self,
        analysis: Dict[str, Any],
        request: Dict[str, Any]
    ) -> Dict[str, Any]:

        objects = request.get(
            "requested_objects", []
        )

        object_analysis = {

            "success": analysis.get("success", False),

            "objects": self.normalize_detections(
                analysis.get("objects", [])
            )

        }

        object_evidence = evaluate_object_evidence(
            object_analysis,
            objects
        )

        activities = request.get(
            "requested_activities", []
        )

        attributes = request.get(
            "requested_attributes", []
        )

        relationships = request.get(
            "requested_relations", []
        )

        # These require dedicated verification models.
        activity_evidence = {

            "requested": activities,

            "verified": False,

            "status": (
                "not_requested"
                if not activities
                else "requires_temporal_action_model"
            )

        }

        attribute_evidence = {

            "requested": attributes,

            "verified": False,

            "status": (
                "not_requested"
                if not attributes
                else "requires_visual_attribute_model"
            )

        }

        relationship_evidence = {

            "requested": relationships,

            "verified": False,

            "status": (
                "not_requested"
                if not relationships
                else "requires_spatial_verification"
            )

        }

        return {

            "objects": object_evidence,

            "activities": activity_evidence,

            "attributes": attribute_evidence,

            "relationships": relationship_evidence

        }

    # ========================================================
    # ANSWER GENERATION
    # ========================================================

    def build_answer(
        self,
        evidence: List[Dict[str, Any]],
        evaluation: Dict[str, Any]
    ) -> str:

        if not evidence:

            detected_text = (
                "No supported objects were detected."
            )

        else:

            names = sorted({

                item["object"]

                for item in evidence

                if item["object"] != "unknown"

            })

            detected_text = (
                "Detected objects: "
                + ", ".join(names)
                if names
                else "No supported object labels were returned."
            )

        object_status = evaluation["objects"]

        if object_status["verified"]:

            query_status = (
                "All requested object classes were detected."
            )

        elif object_status["missing_objects"]:

            query_status = (
                "Some requested object classes were not detected: "
                + ", ".join(
                    object_status["missing_objects"]
                )
            )

        else:

            query_status = (
                "Object verification was unavailable."
            )

        return detected_text + " " + query_status

    # ========================================================
    # MAIN VISUAL QUESTION ANSWERING
    # ========================================================

    def answer_question(
        self,
        image: Any,
        query: str
    ) -> Dict[str, Any]:

        parsed = self.understand_query(query)

        if not parsed.get("valid"):

            return parsed

        analysis = self.inspect_image(image)

        if not analysis.get("success"):

            return {

                "success": False,

                "system": self.engine_name,

                "version": self.version,

                "query": query,

                "answer": "The image could not be analysed.",

                "error": analysis.get("error"),

                "evidence": [],

                "limitations": analysis.get(
                    "limitations", []
                )

            }

        evidence = self.normalize_detections(
            analysis.get("objects", [])
        )

        evaluation = self.evaluate_query(
            analysis,
            parsed["request"]
        )

        answer = self.build_answer(
            evidence,
            evaluation
        )

        limitations = list(
            analysis.get("limitations", [])
        )

        if parsed["request"].get(
            "requested_activities"
        ):

            limitations.append(
                "Activities are parsed but not independently verified."
            )

        if parsed["request"].get(
            "requested_attributes"
        ):

            limitations.append(
                "Visual attributes are parsed but not independently verified."
            )

        if parsed["request"].get(
            "requested_relations"
        ):

            limitations.append(
                "Requested relationships are not independently verified."
            )

        return {

            "success": True,

            "system": self.engine_name,

            "product": self.system_name,

            "version": self.version,

            "query": query,

            "answer": answer,

            "evidence": evidence,

            "relationships": analysis.get(
                "relationships", []
            ),

            "visual_summary": analysis.get(
                "summary",
                analysis.get("visual", {})
            ),

            "query_understanding": parsed["request"],

            "verification": evaluation,

            "limitations": list(dict.fromkeys(limitations))

        }


# ============================================================
# SHARED APPLICATION INTERFACE
# ============================================================

aura_brain = AuraBrain()


def ask_aura(image, query):

    return aura_brain.answer_question(
        image=image,
        query=query
    )


def inspect_with_aura(image):

    return aura_brain.inspect_image(image)
                
