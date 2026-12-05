import cv2
import numpy as np
import pytest

from src.vision import inspect_video


def test_video_fallback_reports_frame_change_without_safety_claim(tmp_path):
    path = tmp_path / "change.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (32, 32))
    if not writer.isOpened():
        pytest.skip("MJPG video encoding is unavailable in this environment.")
    writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.write(np.full((32, 32, 3), 255, dtype=np.uint8))
    writer.release()

    result = inspect_video(path)

    assert result["frames_read"] == 2
    assert result["sampled_frames"] == 2
    assert result["mean_normalized_frame_difference"] > 0
    assert result["events"] == []
    assert result["detector_status"] == "unavailable"
    assert result["safety_inference"] == "none"
    limited = inspect_video(path, max_decoded_frames=1)
    assert limited["frames_read"] == 1
    assert limited["truncated"] is True


def test_video_sampling_limits_are_validated(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        inspect_video(tmp_path / "missing.avi", max_decoded_frames=0)
