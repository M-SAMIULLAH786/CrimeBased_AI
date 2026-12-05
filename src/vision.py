import math
from pathlib import Path

import cv2
import numpy as np


class VideoInspectionError(ValueError):
    """Raised when an uploaded file cannot be decoded as video."""


def inspect_video(
    path: str | Path,
    *,
    max_decoded_frames: int = 10000,
    max_sampled_frames: int = 300,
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
        stride = max(1, math.ceil(declared_frames / max_sampled_frames)) if declared_frames > 0 else 1
        decoded_frames = 0
        sampled_frames = 0
        differences = []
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
            "events": [],
            "detector_status": "unavailable",
            "safety_inference": "none",
            "limitations": (
                "Frame differences describe visual change only. They are not event detections, "
                "do not indicate danger or safety, and do not generate alerts."
            ),
        }
    finally:
        capture.release()
