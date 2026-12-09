"""
Optional secondary validator using the Gemini API (gemini-3.5-flash).

Gemini is used ONLY to assess photo quality (blur, lighting,
face visibility, whether the image is a real photo of a person).
It is NEVER used for face matching or identity verification.

If GEMINI_ENABLED is false or the API key is missing, every
check returns "skipped" so the app works without Gemini.
"""

from __future__ import annotations

import json
import os
import mimetypes

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except Exception:
    genai = None
    types = None
    GENAI_AVAILABLE = False


_MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
_ENABLED = os.getenv("GEMINI_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
_CLIENT = None


def _get_client():
    global _CLIENT
    if _CLIENT is None and GENAI_AVAILABLE:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        _CLIENT = genai.Client(api_key=api_key)
    return _CLIENT


PROMPT = """You are validating a photograph uploaded to a missing-person
reporting system. A human disaster-response agent will later review it.

Look at the image and answer ONLY with a JSON object with these keys:

{
  "contains_person": true | false,
  "face_visible":    true | false,
  "face_count":      integer,
  "image_quality":   "good" | "acceptable" | "poor",
  "is_screenshot":   true | false,
  "is_photo_of_photo_or_screen": true | false,
  "issues":          [list of short strings, may be empty]
}

Rules:
- "contains_person" must be true ONLY if a real human body is clearly visible.
- "face_visible"    must be true ONLY if at least one human face is clearly visible
                    (not a profile from behind, not obscured, not a mask).
- "image_quality"   reflects blur / lighting / resolution. "poor" means
                    the photo is unlikely to be usable for identification.
- "is_screenshot"   true if the image is clearly a UI screenshot.
- "is_photo_of_photo_or_screen"
                    true if it looks like a photo taken of a printed photo,
                    a phone screen, or a monitor.
- Do NOT attempt to identify the person. Do NOT comment on age, gender,
  ethnicity, or identity.
- If unsure, be conservative (return false for person/face).
"""


def assess_photo(image_path: str) -> dict:
    """
    Return a dict with the assessment, or a permissive default if
    Gemini is disabled/unavailable. Never raises on API errors —
    logs and returns "skipped" so the upload is not blocked by
    Gemini outages.
    """
    if not _ENABLED or not GENAI_AVAILABLE:
        return {"skipped": True, "reason": "Gemini disabled or unavailable"}

    if not os.path.exists(image_path):
        return {"skipped": True, "reason": "file not found"}

    try:
        client = _get_client()
        mime, _ = mimetypes.guess_type(image_path)
        with open(image_path, "rb") as fh:
            image_bytes = fh.read()

        response = client.models.generate_content(
            model=_MODEL_NAME,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime or "image/jpeg"),
                PROMPT,
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.LOW
                ),
            ),
        )

        text = (response.text or "").strip()
        if text.startswith("```"):
            text = text.strip("`").split("\n", 1)[-1].rsplit("```", 1)[0]

        data = json.loads(text)
        return {
            "skipped": False,
            "contains_person": bool(data.get("contains_person", False)),
            "face_visible":    bool(data.get("face_visible", False)),
            "face_count":      int(data.get("face_count", 0) or 0),
            "image_quality":   str(data.get("image_quality", "acceptable")),
            "is_screenshot":   bool(data.get("is_screenshot", False)),
            "is_photo_of_photo_or_screen": bool(
                data.get("is_photo_of_photo_or_screen", False)
            ),
            "issues": list(data.get("issues") or []),
        }

    except Exception as exc:
        print(f"[gemini_validator] API error, skipping: {exc}")
        return {"skipped": True, "reason": f"Gemini error: {exc}"}
