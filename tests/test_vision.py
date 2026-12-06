import cv2
import numpy as np
import pytest

from src.vision import EventDetection, _parse_vision_json, extract_evidence_frames, inspect_video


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
    assert [event["type"] for event in result["events"]] == ["rapid_visual_change"]
    assert result["observations"] == result["events"]
    assert result["detector_status"] == "unavailable"
    assert result["safety_inference"] == "none"
    assert result["width"] == 32
    assert result["height"] == 32
    assert result["sample_timestamps_seconds"] == [0.0, 0.2]
    evidence = extract_evidence_frames(path, max_frames=2)
    assert [frame["timestamp_seconds"] for frame in evidence] == [0.0, 0.2]
    assert evidence[0]["frame"].shape == (32, 32, 3)
    limited = inspect_video(path, max_decoded_frames=1)
    assert limited["frames_read"] == 1
    assert limited["truncated"] is True


def test_video_sampling_limits_are_validated(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        inspect_video(tmp_path / "missing.avi", max_decoded_frames=0)


def test_event_detector_interface_only_reports_explicit_model_results(tmp_path):
    path = tmp_path / "detector.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (32, 32))
    if not writer.isOpened():
        pytest.skip("MJPG video encoding is unavailable in this environment.")
    writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.release()

    class ExplicitTestDetector:
        detector_id = "test-event-model"

        def detect(self, frame, *, timestamp_seconds):
            assert frame.shape == (32, 32, 3)
            return [EventDetection("test_event", 0.8, f"Test detection at {timestamp_seconds:.1f}s.")]

    result = inspect_video(path, detector=ExplicitTestDetector())
    assert result["detector_status"] == "test-event-model"
    assert result["events"][0]["type"] == "test_event"
    assert result["safety_inference"] == "none"



def test_gemini_parser_keeps_event_priority_separate_from_people_and_sanitizes_items():
    evidence = [{"timestamp_seconds": 4.5}]
    rows = _parse_vision_json(
        '{"frames":[{"frame_index":0,"event_type":"visible_smoke_or_flame",'
        '"review_priority":"high","confidence":0.91,"description":"Visible smoke near a vehicle.",'
        '"visible_items":["vehicle","road",12]}]}',
        evidence,
    )
    assert len(rows) == 1
    assert rows[0]["timestamp_seconds"] == 4.5
    assert rows[0]["hazard_review_level"] == "high"
    assert rows[0]["visible_items"] == ["vehicle", "road"]
    assert rows[0]["human_review_required"] is True
    assert "person" not in rows[0]



def test_evidence_sampling_can_take_one_frame_per_second(tmp_path):
    path = tmp_path / "interval.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (32, 32))
    if not writer.isOpened():
        pytest.skip("MJPG video encoding is unavailable in this environment.")
    for value in range(20):
        writer.write(np.full((32, 32, 3), value, dtype=np.uint8))
    writer.release()

    evidence = extract_evidence_frames(path, max_frames=8, interval_seconds=1.0)

    assert [round(frame["timestamp_seconds"], 2) for frame in evidence] == [0.0, 1.0, 2.0, 3.0]


def test_huggingface_fallback_requires_explicit_provider_supported_model():
    from src.vision import VisionAPIError, analyze_evidence_with_huggingface

    with pytest.raises(VisionAPIError, match="Set HF_MODEL"):
        analyze_evidence_with_huggingface(
            [{"timestamp_seconds": 0.0, "frame": np.zeros((8, 8, 3), dtype=np.uint8)}],
            api_key="test-token",
            model=None,
        )
