"""
Secondary gate: verify a photograph contains at least one person.

dlib's HOG face detector can false-positive on dog faces, statues,
masks, and some logos. YOLO's COCO 'person' class (id 0) does not —
it is trained on annotated human bodies and will not fire on a dog.

This module is independent of face_model: it answers "is there a
person here?", while face_model answers "is there a face here?".
A photograph must pass BOTH to be accepted.
"""

from __future__ import annotations

import os

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except Exception:
    YOLO = None
    YOLO_AVAILABLE = False

_MODEL = None
_CONFIDENCE_THRESHOLD = 0.60


def _get_model():
    global _MODEL
    if _MODEL is None and YOLO_AVAILABLE:
        _MODEL = YOLO("yolov8n.pt")
    return _MODEL


def contains_person(image_path: str) -> tuple[bool, str]:
    """
    Return (True, "") if the photo shows at least one person,
    else (False, reason). If YOLO isn't installed, fail open.
    """
    if not YOLO_AVAILABLE:
        return True, "YOLO not installed; person check skipped"

    if not os.path.exists(image_path):
        return False, "Photo file not found"

    model = _get_model()
    results = model.predict(
        source=image_path,
        conf=_CONFIDENCE_THRESHOLD,
        verbose=False,
    )

    for result in results:
        for box in result.boxes:
            if int(box.cls[0]) == 0:   # COCO class 0 = person
                return True, ""

    return False, "No human body detected in the photograph"
