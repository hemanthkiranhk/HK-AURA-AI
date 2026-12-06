
from ultralytics import YOLO

# Load a lightweight pre-trained object detection model
model = YOLO("yolov8n.pt")


def detect_objects(frame):
    """
    Detect general objects in an RGB video frame.
    Does not identify or recognise individual people.
    """

    results = model.predict(
        source=frame,
        conf=0.40,
        verbose=False
    )

    detected_objects = []

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            label = model.names[class_id]

            # Exclude person detection
            if label == "person":
                continue

            detected_objects.append(label)

    annotated_frame = results[0].plot()

    return annotated_frame, detected_objects
  
