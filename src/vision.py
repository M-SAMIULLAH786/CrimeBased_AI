import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


class VideoInspectionError(ValueError):
    """Raised when an uploaded file cannot be decoded as video."""


@dataclass(frozen=True)
class EventDetection:
    event_type: str
    confidence: float
    explanation: str


class VideoEventDetector(Protocol):
    detector_id: str

    def detect(self, frame: np.ndarray, *, timestamp_seconds: float) -> list[EventDetection]:
        """Return event-specific detections for one sampled frame."""


def extract_evidence_frames(path: str | Path, *, max_frames: int = 3) -> list[dict]:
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
            timestamp = index / fps if math.isfinite(fps) and fps > 0 else None
            evidence.append({
                "frame_index": index,
                "timestamp_seconds": timestamp if timestamp is not None else 0.0,
                "frame": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            })
        return evidence
    finally:
        capture.release()


def inspect_video(
    path: str | Path,
    *,
    max_decoded_frames: int = 10000,
    max_sampled_frames: int = 300,
    detector: VideoEventDetector | None = None,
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
        decoded_frames = 0
        sampled_frames = 0
        differences = []
        events = []
        sample_timestamps = []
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
            if math.isfinite(fps) and fps > 0:
                sample_timestamps.append(frame_index / fps)
            timestamp_seconds = frame_index / fps if math.isfinite(fps) and fps > 0 else float(frame_index)
            if detector is not None:
                for detection in detector.detect(frame, timestamp_seconds=timestamp_seconds):
                    if (
                        not detection.event_type.strip()
                        or not math.isfinite(detection.confidence)
                        or not 0 <= detection.confidence <= 1
                    ):
                        raise ValueError("Video detector returned an invalid event detection.")
                    events.append({
                        "type": detection.event_type,
                        "confidence": float(detection.confidence),
                        "timestamp_seconds": timestamp_seconds,
                        "explanation": detection.explanation,
                        "detector": detector.detector_id,
                    })
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
            if previous_gray is not None:
                differences.append(float(np.mean(cv2.absdiff(gray, previous_gray))) / 255.0)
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
            "duration_seconds": (
                declared_frames / fps
                if declared_frames > 0 and math.isfinite(fps) and fps > 0
                else None
            ),
            "sample_timestamps_seconds": sample_timestamps,
            "truncated": truncated,
            "mean_normalized_frame_difference": (
                float(np.mean(differences)) if differences else None
            ),
            "max_normalized_frame_difference": (
                float(np.max(differences)) if differences else None
            ),
            "observations": (
                [{
                    "type": "sampled_frame_difference",
                    "mean": float(np.mean(differences)),
                    "maximum": float(np.max(differences)),
                    "unit": "normalized pixel difference (0-1)",
                }]
                if differences
                else []
            ),
            "events": events,
            "detector_status": detector.detector_id if detector is not None else "unavailable",
            "safety_inference": "none",
            "limitations": (
                "Frame differences describe visual change only. They are not event detections, "
                "do not indicate danger or safety, and do not generate alerts."
            ),
        }
    finally:
        capture.release()
