from __future__ import annotations

import base64
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import requests


class VideoInspectionError(ValueError):
    """Raised when an uploaded file cannot be decoded as video."""


class VisionAPIError(RuntimeError):
    """Raised when optional remote visual review is unavailable or invalid."""


@dataclass(frozen=True)
class EventDetection:
    event_type: str
    confidence: float
    explanation: str


class VideoEventDetector(Protocol):
    detector_id: str

    def detect(self, frame: np.ndarray, *, timestamp_seconds: float) -> list[EventDetection]:
        """Return cautious, frame-level observations."""


class OpenCVHOGPersonDetector:
    """CPU-only pedestrian-shape detector bundled with OpenCV (not identity recognition)."""

    detector_id = "opencv-hog-person-v1"

    def __init__(self, *, max_width: int = 640, max_people: int = 12):
        self.max_width = max_width
        self.max_people = max_people
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame: np.ndarray, *, timestamp_seconds: float) -> list[EventDetection]:
        height, width = frame.shape[:2]
        scale = min(1.0, self.max_width / max(width, 1))
        resized = cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale)))) if scale < 1 else frame
        rectangles, weights = self._hog.detectMultiScale(
            resized, winStride=(8, 8), padding=(8, 8), scale=1.05
        )
        count = min(len(rectangles), self.max_people)
        if count == 0:
            return []
        # HOG weights are detector margins, not calibrated probabilities.
        margin = float(np.max(np.asarray(weights).reshape(-1))) if len(weights) else 0.0
        score = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, margin)))))
        kind = "multiple_people_visible" if count >= 3 else "person_shape_visible"
        description = (
            f"OpenCV HOG found {count} pedestrian-like shape(s) in this sampled frame. "
            "This is not identity recognition, a threat assessment, or proof of an incident."
        )
        return [EventDetection(kind, score, description)]


def extract_evidence_frames(
    path: str | Path,
    *,
    max_frames: int = 4,
    interval_seconds: float | None = None,
) -> list[dict]:
    """Extract RGB evidence frames, evenly spaced or at a bounded time interval."""
    if max_frames < 1:
        raise ValueError("Evidence frame limit must be positive.")
    if interval_seconds is not None and interval_seconds <= 0:
        raise ValueError("Evidence interval must be positive.")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise VideoInspectionError("Uploaded file could not be decoded as video.")
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if frame_count <= 0:
            return []
        if interval_seconds is not None and math.isfinite(fps) and fps > 0:
            step = max(1, int(round(fps * interval_seconds)))
            indices = list(range(0, frame_count, step))[:max_frames]
        else:
            indices = np.linspace(0, frame_count - 1, num=min(max_frames, frame_count), dtype=int).tolist()
        evidence = []
        for index in sorted(set(int(value) for value in indices)):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                continue
            timestamp = index / fps if math.isfinite(fps) and fps > 0 else 0.0
            evidence.append({
                "frame_index": index,
                "timestamp_seconds": timestamp,
                "frame": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            })
        return evidence
    finally:
        capture.release()


VISION_EVENT_TYPES = {
    "possible_physical_altercation",
    "fall_or_person_on_ground",
    "visible_smoke_or_flame",
    "vehicle_collision_or_impact",
    "crowd_surge_or_running",
    "no_clear_safety_event",
    "uncertain",
}
REVIEW_PRIORITIES = {"low", "medium", "high"}


def _parse_vision_json(text: str, evidence: list[dict], *, model_name: str = "gemini-vision") -> list[dict]:
    """Validate model output against a small allow-list; model scores remain uncalibrated."""
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^\`\`\`(?:json)?\s*|\s*\`\`\`$", "", candidate, flags=re.I)
    start, end = candidate.find("{"), candidate.rfind("}")
    if start < 0 or end <= start:
        raise VisionAPIError("The vision model did not return a readable JSON result.")
    try:
        payload = json.loads(candidate[start:end + 1])
    except json.JSONDecodeError as exc:
        raise VisionAPIError("The vision model returned invalid JSON. Please retry with a shorter clip.") from exc
    rows = payload.get("frames") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise VisionAPIError("The vision model response is missing its frames list.")

    results = []
    for position, item in enumerate(rows[:len(evidence)]):
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("frame_index", position))
        except (TypeError, ValueError):
            index = position
        if index < 0 or index >= len(evidence):
            continue
        event_type = item.get("event_type", "uncertain")
        if event_type not in VISION_EVENT_TYPES:
            event_type = "uncertain"
        priority = item.get("review_priority", "medium")
        if priority not in REVIEW_PRIORITIES:
            priority = "medium"
        try:
            confidence = float(item.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence)) if math.isfinite(confidence) else 0.0
        description = str(item.get("description", "No reliable description returned."))[:500]
        visible_items = item.get("visible_items", [])
        if not isinstance(visible_items, list):
            visible_items = []
        visible_items = [
            str(value).strip()[:120]
            for value in visible_items[:8]
            if isinstance(value, str) and value.strip()
        ]
        results.append({
            "timestamp_seconds": float(evidence[index]["timestamp_seconds"]),
            "event_type": event_type,
            "review_priority": priority,
            "confidence_uncalibrated": confidence,
            "description": description,
            "visible_items": visible_items,
            "hazard_review_level": priority,
            "model": model_name,
            "human_review_required": True,
        })
    return results


def analyze_evidence_with_groq(
    evidence: list[dict],
    *,
    api_key: str,
    model: str = "qwen/qwen3.8-27b",
    timeout_seconds: int = 60,
) -> list[dict]:
    """Describe up to three sampled video frames with Groq vision; never infer identity or guilt."""
    if not api_key or not api_key.strip():
        raise VisionAPIError("Groq API key is not configured.")
    if not evidence:
        return []
    if len(evidence) > 3:
        evidence = evidence[:3]

    prompt = (
        "Review these ordered still frames from one user-uploaded video. The application supplies "
        "the original timestamps. Describe only directly visible, observable safety-relevant events. "
        "A still frame cannot prove motion; use uncertain when context is insufficient. Only use these "
        "event_type values: " + ", ".join(sorted(VISION_EVENT_TYPES)) + ". "
        "For every frame return frame_index (0-based), event_type, review_priority (low, medium, high), "
        "confidence (0 to 1, uncalibrated estimate), a short factual description, and visible_items "
        "(up to 8 neutral object or scene descriptions). Never identify people or infer identity, age, "
        "ethnicity, emotion, intent, guilt, criminality, or dangerousness. Never label a person suspicious "
        "or assign a person-level risk score. Priority applies only to an observable event and requires "
        "human review. If no safety event is clear, use no_clear_safety_event or uncertain and low priority. "
        'Return JSON only: {"frames":[{"frame_index":0,"event_type":"uncertain",'
        '"review_priority":"low","confidence":0.0,"description":"...","visible_items":["road"]}]}'
    )
    content = [{"type": "text", "text": prompt}]
    for index, item in enumerate(evidence):
        frame = np.asarray(item["frame"])
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise VisionAPIError("An evidence frame has an unsupported image format.")
        ok, encoded = cv2.imencode(
            ".jpg",
            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 78],
        )
        if not ok:
            raise VisionAPIError("Could not encode an evidence frame for Groq visual review.")
        image_data = base64.b64encode(encoded.tobytes()).decode("ascii")
        content.append({
            "type": "text",
            "text": f"Frame {index}; original video timestamp {float(item['timestamp_seconds']):.2f} seconds.",
        })
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
        })

    retryable_statuses = {429, 500, 502, 503, 504}
    response = None
    for attempt in range(3):
        try:
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key.strip()}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": content}],
                    "temperature": 0.1,
                    "max_completion_tokens": 1600,
                    "response_format": {"type": "json_object"},
                },
                timeout=timeout_seconds,
            )
        except requests.RequestException as exc:
            if attempt == 2:
                raise VisionAPIError(
                    "Could not reach Groq after 3 attempts. Offline analysis remains available."
                ) from exc
            time.sleep(2 ** (attempt + 1))
            continue

        if response.status_code == 200:
            break
        if response.status_code not in retryable_statuses:
            raise VisionAPIError(
                f"Groq visual review failed (HTTP {response.status_code}). "
                "Check the API key, model access, and account limits."
            )
        if attempt < 2:
            retry_after = response.headers.get("Retry-After", "")
            try:
                wait_seconds = min(12, max(1, int(float(retry_after))))
            except (TypeError, ValueError):
                wait_seconds = 2 ** (attempt + 1)
            time.sleep(wait_seconds)

    if response is None or response.status_code != 200:
        status = response.status_code if response is not None else "unknown"
        raise VisionAPIError(
            f"Groq is temporarily unavailable (HTTP {status}) after 3 attempts. Try again later."
        )
    try:
        body = response.json()
        output = body["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise VisionAPIError("Groq returned an empty or unsupported vision response.") from exc
    return _parse_vision_json(output, evidence, model_name=model)


def analyze_evidence_with_gemini(
    evidence: list[dict],
    *,
    api_key: str,
    model: str = "gemini-2.5-flash",
    timeout_seconds: int = 60,
) -> list[dict]:
    """Optionally describe a few uploaded-video frames with Gemini; never infer identity or guilt."""
    if not api_key or not api_key.strip():
        raise VisionAPIError("Gemini API key is not configured.")
    if not evidence:
        return []
    if len(evidence) > 4:
        evidence = evidence[:4]

    parts = [{
        "text": (
            "Review these ordered still frames from one user-uploaded video. The timestamps are supplied "
            "by the application. Describe only directly visible, observable safety-relevant events. "
            "Do not identify people, infer identity, age, ethnicity, intent, criminality, guilt, or whether "
            "a person is dangerous. Do not claim that a crime occurred. A single still frame cannot prove "
            "movement; use 'uncertain' when motion or context is needed. Only use these event_type values: "
            + ", ".join(sorted(VISION_EVENT_TYPES)) + ". "
            "For each frame return one object with frame_index (0-based), event_type, review_priority "
            "(low, medium, high; this is event-level review urgency only, never a score for a person), "
            "confidence (0 to 1, an uncalibrated model estimate), a short factual description, and "
            "visible_items: up to 8 neutral descriptions of clearly visible objects or scene elements. "
            "Do not label any person as dangerous, suspicious, criminal, threatening, or assign a risk "
            "score to a person. Do not infer intent, identity, emotion, age, ethnicity, or guilt. "
            "Review priority applies only to an observable safety event: high for clearly visible immediate "
            "hazards such as flames or a clear collision; medium for a plausible fall, smoke, or altercation "
            "that needs prompt human review; low for unclear/minor observations. If no hazard is visible, "
            "use low and no_clear_safety_event or uncertain. Return JSON only in this exact shape: "
            '{"frames":[{"frame_index":0,"event_type":"uncertain","review_priority":"low",'
            '"confidence":0.0,"description":"...","visible_items":["red car","road"]}]}.'
        )
    }]
    for index, item in enumerate(evidence):
        frame = np.asarray(item["frame"])
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise VisionAPIError("An evidence frame has an unsupported image format.")
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            raise VisionAPIError("Could not encode an evidence frame for visual review.")
        parts.append({"text": f"Frame {index}; timestamp {float(item['timestamp_seconds']):.2f} seconds."})
        parts.append({"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(encoded.tobytes()).decode("ascii")}})

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 1200,
            "responseMimeType": "application/json",
        },
    }
    retryable_statuses = {429, 500, 502, 503, 504}
    response = None
    for attempt in range(5):
        try:
            response = requests.post(
                url,
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json=payload,
                timeout=timeout_seconds,
            )
        except requests.RequestException as exc:
            if attempt == 4:
                raise VisionAPIError(
                    "Could not reach Gemini after 5 attempts. Offline OpenCV observations remain available."
                ) from exc
            time.sleep(2 ** (attempt + 1))
            continue
        if response.status_code == 200:
            break
        if response.status_code not in retryable_statuses:
            raise VisionAPIError(
                f"Gemini frame review failed (HTTP {response.status_code}). Check API key and model access."
            )
        if attempt < 4:
            retry_after = response.headers.get("Retry-After", "")
            try:
                wait_seconds = min(30, max(1, int(float(retry_after))))
            except (TypeError, ValueError):
                wait_seconds = 2 ** (attempt + 1)
            time.sleep(wait_seconds)
    if response is None or response.status_code != 200:
        status = response.status_code if response is not None else "unknown"
        raise VisionAPIError(
            f"Gemini frame review is unavailable (HTTP {status}) after 5 attempts. "
            "Quota limits may still apply; try later or use the configured fallback."
        )
    try:
        body = response.json()
        text = body["candidates"][0]["content"]["parts"][0]["text"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise VisionAPIError("The vision provider returned an empty or unsupported response.") from exc
    return _parse_vision_json(text, evidence)




def analyze_evidence_with_huggingface(
    evidence: list[dict],
    *,
    api_key: str,
    model: str | None = None,
    timeout_seconds: int = 90,
) -> list[dict]:
    """Review sampled video frames with a Hugging Face vision-language model."""
    if not api_key or not api_key.strip():
        raise VisionAPIError("Hugging Face token is not configured.")
    if not evidence:
        return []
    if not model or not model.strip():
        raise VisionAPIError(
            "Hugging Face fallback is not configured. Set HF_MODEL to a vision model "
            "that currently lists an enabled Inference Provider on its Hugging Face model page."
        )
    model = model.strip()
    evidence = evidence[:3]
    prompt = (
        "Review these ordered still frames from one user-uploaded video. Each frame has an original "
        "video timestamp supplied by the application. Describe only directly visible, observable "
        "safety-relevant events. A still frame cannot prove motion; use uncertain when context is "
        "insufficient. Only use these event_type values: "
        + ", ".join(sorted(VISION_EVENT_TYPES)) + ". "
        "For each frame return frame_index (0-based), event_type, review_priority (low, medium, high), "
        "confidence (0 to 1, uncalibrated estimate), a short factual description, and visible_items "
        "(up to 8 neutral object or scene descriptions). Never identify people or infer identity, age, "
        "ethnicity, emotion, intent, guilt, criminality, or dangerousness. Never label a person suspicious "
        "or assign a person-level risk score. Priority applies only to an observable event and requires "
        "human review. If no safety event is clear, use no_clear_safety_event or uncertain and low priority. "
        'Return JSON only: {"frames":[{"frame_index":0,"event_type":"uncertain",'
        '"review_priority":"low","confidence":0.0,"description":"...","visible_items":["road"]}]}'
    )
    content = [{"type": "text", "text": prompt}]
    for index, item in enumerate(evidence):
        frame = np.asarray(item["frame"])
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise VisionAPIError("An evidence frame has an unsupported image format.")
        ok, encoded = cv2.imencode(
            ".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 78],
        )
        if not ok:
            raise VisionAPIError("Could not encode an evidence frame for Hugging Face review.")
        image_data = base64.b64encode(encoded.tobytes()).decode("ascii")
        content.append({
            "type": "text",
            "text": f"Frame {index}; original video timestamp {float(item['timestamp_seconds']):.2f} seconds.",
        })
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
        })
    try:
        response = requests.post(
            "https://router.huggingface.co/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key.strip()}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.1,
                "max_tokens": 1600,
                "response_format": {"type": "json_object"},
            },
            timeout=timeout_seconds,
        )
    except requests.RequestException as exc:
        raise VisionAPIError("Could not reach Hugging Face for visual review.") from exc
    if response.status_code != 200:
        # Include a short provider message so deployment logs reveal whether the
        # failure is authentication, model routing, payload validation, or quota.
        detail = (response.text or "").strip().replace("\\n", " ")[:700]
        suffix = f" Provider message: {detail}" if detail else ""
        raise VisionAPIError(
            f"Hugging Face visual review failed (HTTP {response.status_code})."
            f"{suffix}"
        )
    try:
        body = response.json()
        output = body["choices"][0]["message"]["content"]
        if isinstance(output, list):
            output = "".join(
                part.get("text", "") for part in output if isinstance(part, dict)
            )
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise VisionAPIError("Hugging Face returned an empty or unsupported response.") from exc
    return _parse_vision_json(str(output), evidence, model_name=model)


def analyze_video_with_gemini(
    path: str | Path,
    *,
    api_key: str,
    model: str = "gemini-3.8-flash",
    timeout_seconds: int = 90,
) -> list[dict]:
    """Send an explicitly uploaded clip to Gemini for temporal, event-level review."""
    if not api_key or not api_key.strip():
        raise VisionAPIError("Gemini API key is not configured.")
    video_path = Path(path)
    mime_type = {
        ".mp4": "video/mp4", ".mov": "video/quicktime",
        ".avi": "video/x-msvideo", ".mkv": "video/x-matroska",
    }.get(video_path.suffix.lower())
    if not mime_type:
        raise VisionAPIError("Unsupported video format for online review.")
    size = video_path.stat().st_size
    if size > 32 * 1024 * 1024:
        raise VisionAPIError("Online review is limited to 32 MB clips.")
    headers = {"x-goog-api-key": api_key.strip()}
    upload_url = None
    file_name = None
    deadline = time.monotonic() + timeout_seconds
    try:
        with video_path.open("rb") as stream:
            start_response = requests.post(
                "https://generativelanguage.googleapis.com/upload/v1beta/files",
                headers={
                    **headers,
                    "X-Goog-Upload-Protocol": "resumable",
                    "X-Goog-Upload-Command": "start",
                    "X-Goog-Upload-Header-Content-Length": str(size),
                    "X-Goog-Upload-Header-Content-Type": mime_type,
                    "Content-Type": "application/json",
                },
                json={"file": {"display_name": f"safeguard-review-{video_path.name}"}},
                timeout=timeout_seconds,
            )
            if start_response.status_code not in (200, 201):
                raise VisionAPIError(f"Gemini upload initialization failed (HTTP {start_response.status_code}).")
            upload_url = start_response.headers.get("x-goog-upload-url")
            if not upload_url:
                raise VisionAPIError("Gemini did not return an upload URL.")
            upload_response = requests.post(
                upload_url,
                headers={
                    "Content-Length": str(size),
                    "X-Goog-Upload-Offset": "0",
                    "X-Goog-Upload-Command": "upload, finalize",
                },
                data=stream,
                timeout=timeout_seconds,
            )
        if upload_response.status_code not in (200, 201):
            raise VisionAPIError(f"Gemini video upload failed (HTTP {upload_response.status_code}).")
        file_info = upload_response.json().get("file", {})
        file_name = file_info.get("name")
        file_uri = file_info.get("uri")
        file_mime = file_info.get("mimeType", mime_type)
        if not file_name or not file_uri:
            raise VisionAPIError("Gemini upload response did not include a usable file reference.")

        while time.monotonic() < deadline:
            status_response = requests.get(
                f"https://generativelanguage.googleapis.com/v1beta/{file_name}",
                headers=headers,
                timeout=timeout_seconds,
            )
            if status_response.status_code != 200:
                raise VisionAPIError(f"Gemini video status check failed (HTTP {status_response.status_code}).")
            state = status_response.json().get("state")
            if state == "ACTIVE":
                break
            if state == "FAILED":
                raise VisionAPIError("Gemini could not process this video.")
            time.sleep(2)
        else:
            raise VisionAPIError("Gemini video processing timed out. Try a shorter clip.")

        prompt = (
            "Review this user-uploaded video as a safety-event reviewer. Return JSON only with "
            "a top-level 'segments' array. Each segment must describe a time-bounded, directly visible "
            "scene-level safety event, with start_seconds, end_seconds, event_type (only: "
            + ", ".join(sorted(VISION_EVENT_TYPES)) + "), review_priority (low, medium, high), "
            "confidence (uncalibrated 0..1), description (brief factual wording), and visible_items "
            "(up to 8 neutral object/scene descriptions). Analyze temporal context and motion where visible. "
            "Never label a person dangerous, suspicious, criminal, normal/abnormal, or assign any individual "
            "risk score. Do not infer identity, intent, emotion, guilt, age, ethnicity, or criminality. "
            "Priority is only for an observable event: high for a clear immediate hazard (flames/collision), "
            "medium for plausible fall/smoke/altercation needing prompt human review, low for uncertain or "
            "minor cues. Do not claim a crime occurred. If no safety event is clear, return an empty segments "
            'array. JSON shape: {"segments":[{"start_seconds":1.0,"end_seconds":2.0,'
            '"event_type":"uncertain","review_priority":"low",'
            '"confidence":0.0,"description":"...","visible_items":["road"]}]}'
        )
        analysis_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        analysis_payload = {
            "contents": [{"role": "user", "parts": [
                {"file_data": {"mime_type": file_mime, "file_uri": file_uri}},
                {"text": prompt},
            ]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 2400,
                "responseMimeType": "application/json",
            },
        }

        # Gemini can return transient overload/rate-limit responses. Retry those
        # without re-uploading the video; the uploaded file URI remains reusable.
        retryable_statuses = {429, 500, 502, 503, 504}
        response = None
        last_network_error = None
        for attempt in range(4):
            try:
                response = requests.post(
                    analysis_url,
                    headers={**headers, "Content-Type": "application/json"},
                    json=analysis_payload,
                    timeout=timeout_seconds,
                )
                last_network_error = None
            except requests.RequestException as exc:
                last_network_error = exc
                if attempt == 3:
                    raise VisionAPIError(
                        "Could not reach Gemini for video analysis after 4 attempts. "
                        "Please retry later; offline analysis remains available."
                    ) from exc
                time.sleep(2 ** (attempt + 1))
                continue

            if response.status_code == 200:
                break
            if response.status_code not in retryable_statuses:
                raise VisionAPIError(
                    f"Gemini video analysis failed (HTTP {response.status_code}). "
                    "Check the model name, API access, and request limits."
                )
            if attempt < 3:
                # Respect a short numeric Retry-After hint when provided.
                retry_after = response.headers.get("Retry-After", "")
                try:
                    wait_seconds = min(15, max(1, int(float(retry_after))))
                except (TypeError, ValueError):
                    wait_seconds = 2 ** (attempt + 1)
                time.sleep(wait_seconds)

        if response is None or response.status_code != 200:
            status = response.status_code if response is not None else "unknown"
            raise VisionAPIError(
                f"Gemini video analysis is temporarily unavailable (HTTP {status}) "
                "after 4 attempts. Please try again later."
            )
        body = response.json()
        output = body["candidates"][0]["content"]["parts"][0]["text"]
        match_start, match_end = output.find("{"), output.rfind("}")
        if match_start < 0 or match_end <= match_start:
            raise VisionAPIError("Gemini returned an unreadable video review.")
        payload = json.loads(output[match_start:match_end + 1])
        segments = payload.get("segments") if isinstance(payload, dict) else None
        if not isinstance(segments, list):
            raise VisionAPIError("Gemini video review is missing its segments list.")
        cleaned = []
        for item in segments[:30]:
            if not isinstance(item, dict):
                continue
            try:
                start = max(0.0, float(item.get("start_seconds", 0)))
                end = max(start, float(item.get("end_seconds", start)))
                confidence = max(0.0, min(1.0, float(item.get("confidence", 0))))
            except (TypeError, ValueError):
                continue
            event_type = item.get("event_type", "uncertain")
            if event_type not in VISION_EVENT_TYPES:
                event_type = "uncertain"
            priority = item.get("review_priority", "low")
            if priority not in REVIEW_PRIORITIES:
                priority = "low"
            items = item.get("visible_items", [])
            if not isinstance(items, list):
                items = []
            cleaned.append({
                "start_seconds": start,
                "end_seconds": end,
                "event_type": event_type,
                "review_priority": priority,
                "hazard_review_level": priority,
                "confidence_uncalibrated": confidence,
                "description": str(item.get("description", "No reliable description returned."))[:500],
                "visible_items": [str(x).strip()[:120] for x in items[:8] if isinstance(x, str) and x.strip()],
                "model": model,
                "human_review_required": True,
            })
        return cleaned
    except requests.RequestException as exc:
        raise VisionAPIError("Could not reach Gemini. Offline analysis remains available.") from exc
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        if isinstance(exc, VisionAPIError):
            raise
        raise VisionAPIError("Gemini returned an invalid video review response.") from exc
    finally:
        if file_name:
            try:
                requests.delete(
                    f"https://generativelanguage.googleapis.com/v1beta/{file_name}",
                    headers=headers,
                    timeout=10,
                )
            except requests.RequestException:
                pass


def inspect_video(
    path: str | Path,
    *,
    max_decoded_frames: int = 10000,
    max_sampled_frames: int = 180,
    detector: VideoEventDetector | None = None,
    motion_threshold: float = 0.16,
) -> dict:
    if max_decoded_frames < 1 or max_sampled_frames < 1:
        raise ValueError("Frame processing limits must be positive.")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise VideoInspectionError("Uploaded file could not be decoded as video.")
    try:
        declared_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        stride = max(1, math.ceil(declared_frames / max_sampled_frames)) if declared_frames > 0 else 1
        decoded_frames = sampled_frames = 0
        differences: list[float] = []
        events: list[dict] = []
        sample_timestamps: list[float] = []
        previous_gray = None
        reached_eof = False

        while decoded_frames < max_decoded_frames and sampled_frames < max_sampled_frames:
            ok, frame = capture.read()
            if not ok:
                reached_eof = True
                break
            frame_index = decoded_frames
            decoded_frames += 1
            if frame_index % stride:
                continue
            timestamp = frame_index / fps if math.isfinite(fps) and fps > 0 else float(frame_index)
            sample_timestamps.append(timestamp)
            if detector is not None:
                for detection in detector.detect(frame, timestamp_seconds=timestamp):
                    if not detection.event_type.strip() or not math.isfinite(detection.confidence) or not 0 <= detection.confidence <= 1:
                        raise ValueError("Video detector returned an invalid event detection.")
                    events.append({
                        "type": detection.event_type,
                        "confidence": float(detection.confidence),
                        "timestamp_seconds": timestamp,
                        "explanation": detection.explanation,
                        "detector": detector.detector_id,
                    })
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
            if previous_gray is not None:
                difference = float(np.mean(cv2.absdiff(gray, previous_gray))) / 255.0
                differences.append(difference)
                if difference >= motion_threshold:
                    events.append({
                        "type": "rapid_visual_change",
                        "confidence": min(1.0, difference / max(motion_threshold * 2, 0.01)),
                        "timestamp_seconds": timestamp,
                        "explanation": "Large pixel change between sampled frames; this can be camera movement, lighting, or scene motion and is not a violence/crime classification.",
                        "detector": "opencv-frame-difference",
                    })
            previous_gray = gray
            sampled_frames += 1

        reached_limit = decoded_frames >= max_decoded_frames or sampled_frames >= max_sampled_frames
        truncated = reached_limit and not reached_eof and (declared_frames <= 0 or declared_frames > decoded_frames)
        return {
            "declared_frame_count": declared_frames if declared_frames > 0 else None,
            "frames_read": decoded_frames,
            "sampled_frames": sampled_frames,
            "sample_stride": stride,
            "fps": fps if math.isfinite(fps) and fps > 0 else None,
            "width": width if width > 0 else None,
            "height": height if height > 0 else None,
            "duration_seconds": declared_frames / fps if declared_frames > 0 and math.isfinite(fps) and fps > 0 else None,
            "sample_timestamps_seconds": sample_timestamps,
            "truncated": truncated,
            "mean_normalized_frame_difference": float(np.mean(differences)) if differences else None,
            "max_normalized_frame_difference": float(np.max(differences)) if differences else None,
            "events": events,
            "observations": events,
            "detector_status": detector.detector_id if detector is not None else "unavailable",
            "event_count": len(events),
            "safety_inference": "none",
            "limitations": "This prototype detects pedestrian-like shapes and large visual changes only. Optional vision-model descriptions are fallible observations, not crime/intent/danger classification. All flags require human review.",
        }
    finally:
        capture.release()
