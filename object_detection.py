
from ultralytics import YOLO
from collections import Counter

# Lightweight pretrained object detection model
model = YOLO("yolov8n.pt")


def detect_objects(frame, confidence=0.25):
    """
    Detect general objects.
    Individual person detection is excluded.
    """

    results = model.predict(
        source=frame,
        conf=confidence,
        verbose=False
    )

    detected_objects = []
    detections = []

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            label = model.names[class_id]
            score = float(box.conf[0])

            # Exclude person category
            if label == "person":
                continue

            detected_objects.append(label)

            detections.append({
                "object": label,
                "confidence": round(score, 3)
            })

    annotated_frame = results[0].plot()

    return annotated_frame, detections


def summarize_objects(all_detections):
    return dict(Counter(all_detections))
    
