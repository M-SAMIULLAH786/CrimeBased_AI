from __future__ import annotations

import base64
import json
import math
import os
import re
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


def extract_evidence_frames(path: str | Path, *, max_frames: int = 4) -> list[dict]:
    """Extract evenly spaced RGB evidence frames with source timestamps."""
    if max_frames < 1:
        raise ValueError("Evidence frame limit must be positive.")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise VideoInspectionError("Uploaded file could not be decoded as video.")
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if frame_count <= 0:
            return []
        indices = np.linspace(0, frame_count - 1, num=min(max_frames, frame_count), dtype=int)
        evidence = []
        for index in sorted(set(indices.tolist())):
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


def _parse_vision_json(text: str, evidence: list[dict]) -> list[dict]:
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
            "model": "gemini-vision",
            "human_review_required": True,
        })
    return results


def analyze_evidence_with_gemini(
    evidence: list[dict],
    *,
    api_key: str,
    model: str = "gemini-3.8-flash",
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
    try:
        response = requests.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json={
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {
                    "temperature": 0.1,
                    "maxOutputTokens": 1200,
                    "responseMimeType": "application/json",
                },
            },
            timeout=timeout_seconds,
        )
    except requests.RequestException as exc:
        raise VisionAPIError("Could not reach the vision provider. Offline video analysis is still available.") from exc
    if response.status_code != 200:
        # Do not echo provider response bodies; they can contain request metadata.
        raise VisionAPIError(f"Vision provider returned HTTP {response.status_code}. Check API access/quota and try again.")
    try:
        body = response.json()
        text = body["candidates"][0]["content"]["parts"][0]["text"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise VisionAPIError("The vision provider returned an empty or unsupported response.") from exc
    return _parse_vision_json(text, evidence)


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
