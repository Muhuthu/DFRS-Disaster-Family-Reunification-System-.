"""
DFRS face recognition model.

How it works
------------
1. Detection   - find faces in a photo (dlib HOG detector by default,
                 or the CNN detector if FACE_DETECTION_MODEL=cnn).
                 If nothing is found, the image is upsampled once and
                 detection is retried (helps with small / distant faces).
2. Alignment   - dlib's 68-point landmark model aligns the face.
3. Embedding   - a pre-trained ResNet-34 network (dlib, trained on ~3M
                 faces, 99.38% on the LFW benchmark) turns the aligned
                 face into a 128-number vector ("face embedding").
4. Matching    - two faces are compared by the Euclidean distance between
                 their embeddings. Small distance = same person.
                 For a person with several photos, every photo pair is
                 compared and the closest pair is used.
5. Decision    - the distance is turned into a calibrated confidence
                 percentage and a confidence band (strong / probable /
                 possible / unlikely). A human agent always makes the
                 final decision.

The module has no database code: app.py stores the embeddings so each
photo is only processed once.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np

try:
    import face_recognition
    FACE_LIB_AVAILABLE = True
except Exception:  # pragma: no cover - depends on dlib being installed
    face_recognition = None
    FACE_LIB_AVAILABLE = False

from PIL import Image, ImageOps


MODEL_VERSION = "dlib-resnet34-v1"

# Distance thresholds (Euclidean distance between 128-d embeddings).
# 0.6 is dlib's published operating point; the tighter bands below
# reduce false matches, which matter more than misses in this setting
# because a wrong match sends a family to the wrong person.
STRONG_THRESHOLD = 0.40
PROBABLE_THRESHOLD = 0.50
POSSIBLE_THRESHOLD = 0.60

# Large photos are shrunk before detection: much faster, no real
# accuracy loss for face-sized regions.
MAX_IMAGE_SIDE = 1600


@dataclass
class FaceEncodingResult:
    """Outcome of encoding one photo."""
    encoding: np.ndarray | None
    face_count: int
    face_size: int = 0          # width in pixels of the chosen face box
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.encoding is not None


@dataclass
class FaceComparison:
    """Outcome of comparing two people (each may have several photos)."""
    distance: float
    similarity: float           # calibrated 0-100
    band: str                   # strong / probable / possible / unlikely
    band_label: str
    is_match: bool              # distance <= POSSIBLE_THRESHOLD
    best_pair: tuple[str, str]  # (photo_a, photo_b) that produced distance
    pairs_compared: int
    all_pairs: list[tuple[str, str, float]] = field(default_factory=list)


def detection_model() -> str:
    model = os.getenv("FACE_DETECTION_MODEL", "hog").lower()
    return model if model in ("hog", "cnn") else "hog"


def _load_image(path: str) -> np.ndarray:
    """Load a photo as RGB, honour EXIF rotation, shrink if huge."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)   # phone photos are often rotated
        img = img.convert("RGB")
        longest = max(img.size)
        if longest > MAX_IMAGE_SIDE:
            scale = MAX_IMAGE_SIDE / longest
            img = img.resize(
                (int(img.width * scale), int(img.height * scale)),
                Image.LANCZOS,
            )
        return np.array(img)


def encode_photo(path: str) -> FaceEncodingResult:
    """
    Produce the 128-d embedding for the main face in a photo.

    If several faces are present, the largest one is used (the subject
    is normally closest to the camera).
    """
    if not FACE_LIB_AVAILABLE:
        return FaceEncodingResult(None, 0, message="face_recognition is not installed")

    if not os.path.exists(path):
        return FaceEncodingResult(None, 0, message="Photo file not found")

    try:
        image = _load_image(path)
    except Exception as exc:
        return FaceEncodingResult(None, 0, message=f"Could not read image: {exc}")

    model = detection_model()
    boxes = face_recognition.face_locations(image, number_of_times_to_upsample=1, model=model)
    if not boxes:
        # Retry with more upsampling for small faces.
        boxes = face_recognition.face_locations(image, number_of_times_to_upsample=2, model=model)

    if not boxes:
        return FaceEncodingResult(None, 0, message="No face detected")

    # (top, right, bottom, left) -> pick the largest box
    def area(box):
        top, right, bottom, left = box
        return (bottom - top) * (right - left)

    main_box = max(boxes, key=area)
    encodings = face_recognition.face_encodings(
        image, known_face_locations=[main_box], num_jitters=1, model="large"
    )
    if not encodings:
        return FaceEncodingResult(None, len(boxes), message="Face found but could not be encoded")

    face_width = main_box[1] - main_box[3]
    message = ""
    if len(boxes) > 1:
        message = f"{len(boxes)} faces in photo; the largest was used"
    elif face_width < 60:
        message = "Face is very small; result may be less reliable"

    return FaceEncodingResult(encodings[0], len(boxes), face_width, message)


def distance_to_similarity(distance: float) -> float:
    """
    Map an embedding distance to a 0-100 confidence score.

    A logistic curve centred between the 'probable' and 'possible'
    thresholds: 0.30 -> ~95%, 0.40 -> ~86%, 0.50 -> ~65%,
    0.60 -> ~35%, 0.70 -> ~14%. This reads more honestly than the
    old (1 - distance) * 100, which showed 40% for a borderline match.
    """
    score = 100.0 / (1.0 + math.exp(12.0 * (distance - 0.55)))
    return round(max(0.0, min(100.0, score)), 2)


def confidence_band(distance: float) -> tuple[str, str]:
    if distance <= STRONG_THRESHOLD:
        return "strong", "Strong match"
    if distance <= PROBABLE_THRESHOLD:
        return "probable", "Probable match"
    if distance <= POSSIBLE_THRESHOLD:
        return "possible", "Possible match - needs more evidence"
    return "unlikely", "Unlikely to be the same person"


def compare_encodings(
    encodings_a: list[tuple[str, np.ndarray]],
    encodings_b: list[tuple[str, np.ndarray]],
) -> FaceComparison | None:
    """
    Compare every photo of person A with every photo of person B.

    encodings_* are lists of (photo_filename, embedding).
    Returns None if either side has no usable face.
    """
    if not encodings_a or not encodings_b:
        return None

    pairs = []
    matrix_b = np.array([enc for _, enc in encodings_b])
    for name_a, enc_a in encodings_a:
        distances = np.linalg.norm(matrix_b - enc_a, axis=1)
        for (name_b, _), dist in zip(encodings_b, distances):
            pairs.append((name_a, name_b, float(dist)))

    pairs.sort(key=lambda p: p[2])
    best = pairs[0]
    band, label = confidence_band(best[2])

    return FaceComparison(
        distance=round(best[2], 4),
        similarity=distance_to_similarity(best[2]),
        band=band,
        band_label=label,
        is_match=best[2] <= POSSIBLE_THRESHOLD,
        best_pair=(best[0], best[1]),
        pairs_compared=len(pairs),
        all_pairs=pairs,
    )


def encoding_to_bytes(encoding: np.ndarray) -> bytes:
    return np.asarray(encoding, dtype=np.float64).tobytes()


def encoding_from_bytes(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.float64)
