
from typing import Any, Dict, List


def box_center(box):
    x1, y1, x2, y2 = map(float, box)
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def box_area(box):
    x1, y1, x2, y2 = map(float, box)
    return max(0, x2 - x1) * max(0, y2 - y1)


def box_distance(box_a, box_b):
    ax, ay = box_center(box_a)
    bx, by = box_center(box_b)

    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def analyze_relationships(
    detections: List[Dict[str, Any]],
    person_label="person"
):
    people = [
        item for item in detections
        if item.get("label", item.get("object", "")).lower()
        == person_label
        and item.get("box") is not None
    ]

    objects = [
        item for item in detections
        if item.get("label", item.get("object", "")).lower()
        != person_label
        and item.get("box") is not None
    ]

    relationships = []

    for person in people:
        person_box = person["box"]
        person_area = box_area(person_box)

        if person_area <= 0:
            continue

        for obj in objects:
            obj_box = obj["box"]

            distance = box_distance(person_box, obj_box)

            ox1, oy1, ox2, oy2 = map(float, obj_box)
            px1, py1, px2, py2 = map(float, person_box)

            center_x, center_y = box_center(obj_box)

            inside_person_box = (
                px1 <= center_x <= px2
                and py1 <= center_y <= py2
            )

            relative_distance = distance / max(
                person_area ** 0.5, 1
            )

            relationships.append({
                "person_object": person_label,
                "object": obj.get(
                    "label",
                    obj.get("object", "unknown")
                ),
                "spatially_associated": (
                    inside_person_box or relative_distance < 0.35
                ),
                "relative_distance": round(
                    relative_distance, 3
                ),
                "relationship_type": "spatial proximity only"
            })

    return relationships
  
