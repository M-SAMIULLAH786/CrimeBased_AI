import json
import os
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from src.analytics import filter_incidents, incident_quality_report
from src.demo import (
    DEMO_AREAS,
    build_demo_signals,
    fuse_demo_signals,
    generate_demo_incidents,
    generate_demo_sensor_readings,
    transition_demo_alert,
)
from src.historical import FEATURES, daily_area_counts, predict_area, train_evaluate
from src.vision import (
    OpenCVHOGPersonDetector,
    VisionAPIError,
    VideoInspectionError,
    analyze_evidence_with_gemini,
    analyze_evidence_with_huggingface,
    extract_evidence_frames,
    inspect_video,
)


PAGES = [
    "Main Dashboard",
    "Geographic Intelligence",
    "Video Intelligence",
    "Live Camera",
    "Incident Management",
    "Alert Management",
    "Sensor Monitoring",
    "AI Model Center",
    "Settings and Security",
    "Operations & Reports",
    "Scenario Lab",
    "System Diagnostics",
]


def _initialize_demo_data() -> None:
    if "demo_incidents" not in st.session_state:
        st.session_state.demo_incidents = generate_demo_incidents()
    if "demo_sensors" not in st.session_state:
        st.session_state.demo_sensors = generate_demo_sensor_readings()
    if "demo_alerts" not in st.session_state:
        signals = build_demo_signals(st.session_state.demo_incidents, st.session_state.demo_sensors)
        st.session_state.demo_alerts = fuse_demo_signals(signals)
    st.session_state.demo_user = {
        "username": "demo-operator",
        "role": "demo reviewer",
        "permissions": ["view synthetic data", "review demo alerts", "train local baseline"],
    }


def _train_baseline() -> None:
    model, metrics = train_evaluate(st.session_state.demo_incidents)
    daily = daily_area_counts(st.session_state.demo_incidents)
    test_start = pd.Timestamp(metrics["test_start"])
    holdout = daily[daily["date"] >= test_start].copy()
    holdout["predicted"] = model.predict(holdout[FEATURES]).clip(min=0)
    holdout["residual"] = holdout["incident_count"] - holdout["predicted"]
    st.session_state.demo_model = model
    st.session_state.demo_metrics = metrics
    st.session_state.demo_holdout = holdout


def build_demo_forecasts(model, incidents: pd.DataFrame) -> pd.DataFrame:
    last_incident = pd.to_datetime(incidents["timestamp"], utc=True).max().normalize()
    dates = pd.date_range(last_incident + pd.Timedelta(days=1), periods=7, freq="D")
    rows = []
    for area_id, latitude, longitude in DEMO_AREAS:
        for date in dates:
            rows.append({
                "area_id": area_id,
                "forecast_for": date,
                "estimated_incidents": predict_area(model, area_id, date),
                "latitude": latitude,
                "longitude": longitude,
                "synthetic": True,
            })
    return pd.DataFrame(rows)


def _forecast_frame() -> pd.DataFrame:
    model = st.session_state.get("demo_model")
    if model is None:
        return pd.DataFrame()
    return build_demo_forecasts(model, st.session_state.demo_incidents)


def _display_priority(priority: str) -> None:
    color = {
        "critical": "🔴",
        "high": "🟠",
        "review": "🟡",
        "advisory": "🔵",
    }.get(priority, "⚪")
    st.markdown(f"**{color} {priority.upper()}**")


def _render_dashboard() -> None:
    incidents = st.session_state.demo_incidents
    sensors = st.session_state.demo_sensors
    alerts = st.session_state.demo_alerts
    cols = st.columns(4)
    cols[0].metric("Synthetic incidents", len(incidents))
    cols[1].metric("Areas represented", incidents["area_id"].nunique())
    cols[2].metric("Sensor anomalies", int(sensors["anomaly"].sum()))
    cols[3].metric(
        "Alerts awaiting review",
        sum(alert["status"] == "pending_verification" for alert in alerts),
    )
    st.caption("Every record and forecast on this page is synthetic; it is not operational intelligence.")

    daily = incidents.assign(date=pd.to_datetime(incidents["timestamp"]).dt.floor("D"))
    timeline = daily.groupby("date").size().rename("synthetic incidents")
    st.subheader("Incident timeline")
    st.line_chart(timeline)
    left, right = st.columns(2)
    with left:
        st.subheader("Incidents by area")
        st.bar_chart(incidents.groupby("area_id").size().rename("incidents"))
    with right:
        st.subheader("Incidents by category")
        st.bar_chart(incidents.groupby("category").size().rename("incidents"))
    model_metrics = st.session_state.get("demo_metrics")
    if model_metrics:
        st.success(
            f"Baseline trained on {model_metrics['train_records']} area-days; "
            f"chronological holdout MAE {model_metrics['mae']:.3f}, "
            f"RMSE {model_metrics['rmse']:.3f}."
        )
    else:
        st.info("Train the synthetic baseline in AI Model Center to enable area-level forecasts.")
    open_alerts = [alert for alert in alerts if alert["status"] not in {"dismissed", "resolved"}]
    if open_alerts:
        st.subheader("Priority alerts for human review")
        st.dataframe(pd.DataFrame([{
            "area": alert["area_id"],
            "category": alert["event_category"],
            "priority": alert["priority"],
            "status": alert["status"],
            "sources": ", ".join(alert["sources"]),
            "synthetic": alert["synthetic"],
        } for alert in open_alerts]), use_container_width=True, hide_index=True)


def _render_geographic() -> None:
    incidents = st.session_state.demo_incidents
    st.subheader("Synthetic area-level intelligence")
    st.caption("Map coordinates and historical counts are generated test data, not verified hotspots.")
    area_counts = incidents.groupby("area_id", as_index=False).agg(
        incident_count=("category", "size"),
        latitude=("latitude", "median"),
        longitude=("longitude", "median"),
    )
    area_counts["synthetic"] = True
    st.map(area_counts.rename(columns={"latitude": "lat", "longitude": "lon"}), size="incident_count")
    st.dataframe(area_counts, use_container_width=True, hide_index=True)
    forecast = _forecast_frame()
    if forecast.empty:
        if st.button("Train baseline and generate forecasts"):
            with st.spinner("Training chronological baseline comparisons..."):
                _train_baseline()
            st.rerun()
        return
    st.subheader("Next 7 days: daily area-count estimates")
    latest = forecast.groupby("area_id", as_index=False).agg(
        estimated_incidents=("estimated_incidents", "mean"),
        latitude=("latitude", "first"),
        longitude=("longitude", "first"),
    )
    st.map(latest.rename(columns={"latitude": "lat", "longitude": "lon"}), size="estimated_incidents")
    st.line_chart(forecast.pivot(index="forecast_for", columns="area_id", values="estimated_incidents"))
    st.dataframe(forecast, use_container_width=True, hide_index=True)
    st.caption("Forecasts estimate daily counts by area only; they do not predict individuals or confirm events.")


def _get_gemini_api_key() -> str | None:
    """Read the Gemini key from server environment or Streamlit Secrets."""
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key.strip()
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip() or None
    except (FileNotFoundError, KeyError, AttributeError):
        return None

def _get_huggingface_token() -> str | None:
    """Read the Hugging Face token from server environment or Streamlit Secrets."""
    token = os.getenv("HF_TOKEN")
    if token:
        return token.strip()
    try:
        return str(st.secrets.get("HF_TOKEN", "")).strip() or None
    except (FileNotFoundError, KeyError, AttributeError):
        return None



def _render_live_camera() -> None:
    """Browser-camera live pedestrian-shape observations; no recording or identity analysis."""
    st.subheader("Live Camera · real-time visual monitoring")
    st.info(
        "Use your browser camera with permission. Frames are processed in memory and are not saved. "
        "The detector reports pedestrian-like shapes only; it does not identify people, infer intent, "
        "or assess whether anyone is suspicious. Human review is required."
    )
    try:
        import threading
        import time
        import av
        from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, WebRtcMode, webrtc_streamer
    except ImportError as exc:
        st.error(f"Live camera dependencies are unavailable: {exc}")
        st.caption("Install the requirements.txt dependencies and restart the app.")
        return

    if "live_camera_stats" not in st.session_state:
        st.session_state.live_camera_stats = {
            "lock": threading.Lock(),
            "people_like_shapes": 0,
            "frames_processed": 0,
            "last_detection_time": None,
            "detections_total": 0,
        }
    stats = st.session_state.live_camera_stats

    class LiveCameraProcessor(VideoProcessorBase):
        def __init__(self):
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            self.frame_index = 0

        def recv(self, frame):
            image = frame.to_ndarray(format="bgr24")
            self.frame_index += 1
            if self.frame_index % 5 == 0:
                height, width = image.shape[:2]
                scale = min(1.0, 480 / max(width, 1))
                resized = cv2.resize(
                    image, (max(1, int(width * scale)), max(1, int(height * scale)))
                ) if scale < 1 else image
                rectangles, weights = self.hog.detectMultiScale(
                    resized, winStride=(8, 8), padding=(8, 8), scale=1.05
                )
                count = min(len(rectangles), 12)
                for (x, y, w, h) in rectangles[:12]:
                    if scale < 1:
                        x, y, w, h = [int(value / scale) for value in (x, y, w, h)]
                    cv2.rectangle(image, (x, y), (x + w, y + h), (40, 200, 120), 2)
                    cv2.putText(
                        image, "person-like shape", (x, max(18, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 200, 120), 1, cv2.LINE_AA,
                    )
                with stats["lock"]:
                    stats["people_like_shapes"] = count
                    stats["frames_processed"] += 5
                    stats["last_detection_time"] = time.time()
                    stats["detections_total"] += count
            return av.VideoFrame.from_ndarray(image, format="bgr24")

    ctx = webrtc_streamer(
        key="safeguard-live-camera",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=LiveCameraProcessor,
        media_stream_constraints={"video": True, "audio": False},
        rtc_configuration=RTCConfiguration({
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        }),
        async_processing=True,
    )
    if ctx.state.playing:
        @st.fragment(run_every="2s")
        def _live_camera_metrics():
            with stats["lock"]:
                people_count = stats["people_like_shapes"]
                frames = stats["frames_processed"]
                total = stats["detections_total"]
                last_seen = stats["last_detection_time"]
            cols = st.columns(3)
            cols[0].metric("Pedestrian-like shapes", people_count)
            cols[1].metric("Frames processed", frames)
            cols[2].metric("Cumulative shape detections", total)
            if last_seen:
                st.caption(f"Last detector update: {time.strftime('%H:%M:%S', time.localtime(last_seen))}")
            st.caption(
                "Counts are approximate HOG detections, not unique people. A person may be counted "
                "again in later frames; false positives and missed detections are possible."
            )
        _live_camera_metrics()
    else:
        st.caption(
            "Start the camera above and allow browser camera access. If connection fails on a restricted "
            "network, try the app locally or configure a TURN server for your deployment."
        )
    if st.button("Reset live-camera counters"):
        with stats["lock"]:
            stats["people_like_shapes"] = 0
            stats["frames_processed"] = 0
            stats["last_detection_time"] = None
            stats["detections_total"] = 0
        st.rerun()

def _render_video() -> None:
    st.subheader("Video Intelligence · visual evidence review")
    st.info(
        "Upload an authorized MP4/AVI/MOV/MKV clip (up to 32 MB). OpenCV performs the offline pass. "
        "Gemini 2.5 Flash reviews up to 8 sampled frames (at most about one frame per second). "
        "If Gemini is unavailable, Hugging Face can review up to 3 frames when HF_TOKEN and HF_MODEL "
        "are configured. Results are fallible and require human review."
    )
    uploaded = st.file_uploader(
        "Upload video (maximum 32 MB)",
        type=["mp4", "avi", "mov", "mkv"],
        help="For reliable processing, use a short clip. Long clips are sampled rather than processed frame-by-frame.",
    )
    if not uploaded:
        st.caption("No live camera access. Only the video you explicitly upload is processed.")
        return
    max_bytes = 32 * 1024 * 1024
    if uploaded.size > max_bytes:
        st.error(f"File is {uploaded.size / (1024 * 1024):.1f} MB. The maximum is 32 MB.")
        return
    st.caption(f"{uploaded.name} · {uploaded.size / (1024 * 1024):.1f} MB")
    gemini_key_available = bool(_get_gemini_api_key())
    hf_token_available = bool(_get_huggingface_token())
    hf_model_available = bool(os.getenv("HF_MODEL", "").strip())
    use_ai_review = st.checkbox(
        "Enable AI visual review (Gemini primary, Hugging Face fallback)",
        value=gemini_key_available or (hf_token_available and hf_model_available),
        help="Gemini receives up to 8 sampled still frames, not the complete video. If Gemini is unavailable, Hugging Face receives up to 3 frames. Configure GEMINI_API_KEY; optionally configure HF_TOKEN and HF_MODEL. Free-tier quotas and provider data policies apply.",
    )
    if st.button("Analyze video", type="primary"):
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=Path(uploaded.name).suffix or ".video", delete=False) as file:
                file.write(uploaded.getbuffer())
                temporary_path = file.name
            with st.spinner("Sampling video frames and running CPU vision analysis..."):
                result = inspect_video(
                    temporary_path,
                    max_decoded_frames=12000,
                    max_sampled_frames=180,
                    detector=OpenCVHOGPersonDetector(),
                )
                evidence = extract_evidence_frames(temporary_path, max_frames=8, interval_seconds=1.0)
            st.session_state.demo_video_result = result
            st.session_state.demo_video_evidence = evidence
            st.session_state.pop("demo_video_ai_review", None)
            st.session_state.demo_video_ai_provider = None
            if use_ai_review:
                gemini_key = _get_gemini_api_key()
                hf_token = _get_huggingface_token()
                hf_model = os.getenv("HF_MODEL", "").strip()
                gemini_error = None
                if gemini_key:
                    try:
                        with st.spinner("Reviewing sampled frames with Gemini 2.5 Flash..."):
                            st.session_state.demo_video_ai_review = analyze_evidence_with_gemini(
                                evidence,
                                api_key=gemini_key,
                                model=os.getenv("SAFEGUARD_GEMINI_FRAME_MODEL", "gemini-2.5-flash"),
                            )
                        st.session_state.demo_video_ai_provider = "Gemini 2.5 Flash"
                    except VisionAPIError as exc:
                        gemini_error = str(exc)
                        st.warning(f"Gemini unavailable: {gemini_error} Trying Hugging Face fallback...")
                if st.session_state.get("demo_video_ai_provider") is None and hf_token:
                    try:
                        with st.spinner("Analyzing sampled evidence frames with Hugging Face fallback..."):
                            st.session_state.demo_video_ai_review = analyze_evidence_with_huggingface(
                                evidence,
                                api_key=hf_token,
                                model=hf_model or None,
                            )
                        st.session_state.demo_video_ai_provider = "Hugging Face"
                    except VisionAPIError as hf_exc:
                        st.error(
                            f"AI review unavailable. Gemini: {gemini_error or 'API key not configured.'} "
                            f"Hugging Face: {hf_exc}"
                        )
                elif st.session_state.get("demo_video_ai_provider") is None:
                    if gemini_error and hf_token and not hf_model:
                        st.error(
                            f"Gemini failed: {gemini_error} Hugging Face fallback also needs HF_MODEL. "
                            "Set HF_MODEL to a vision model that has an enabled Inference Provider. "
                            "Offline observations remain available."
                        )
                    elif gemini_error:
                        st.error(
                            f"Gemini failed and no Hugging Face fallback token is configured: {gemini_error} "
                            "Add HF_TOKEN and HF_MODEL only if you have a provider-supported model. "
                            "Offline observations remain available."
                        )
                    else:
                        st.warning(
                            "No AI provider key is configured. Add GEMINI_API_KEY in Streamlit Secrets. "
                            "Optional Hugging Face fallback needs both HF_TOKEN and HF_MODEL. "
                            "Offline OpenCV observations are still available."
                        )
            st.success(
                f"Analysis complete · {result['sampled_frames']} frames sampled · "
                f"{result['event_count']} offline review flags"
            )
        except (OSError, VideoInspectionError, RuntimeError, ValueError) as exc:
            st.error(f"Could not complete video analysis: {exc}")
        finally:
            if temporary_path and os.path.exists(temporary_path):
                os.unlink(temporary_path)

    result = st.session_state.get("demo_video_result")
    evidence = st.session_state.get("demo_video_evidence", [])
    if result:
        cols = st.columns(4)
        cols[0].metric("Duration", f"{result['duration_seconds']:.1f}s" if result["duration_seconds"] else "Unknown")
        cols[1].metric("Resolution", f"{result['width']}×{result['height']}" if result["width"] and result["height"] else "Unknown")
        cols[2].metric("Frames sampled", result["sampled_frames"])
        cols[3].metric("Offline flags", result["event_count"])
        if result["events"]:
            events = pd.DataFrame(result["events"])
            events["timestamp"] = events["timestamp_seconds"].map(lambda value: f"{value:.2f}s")
            st.subheader("Offline observations · human review required")
            st.dataframe(
                events[["timestamp", "type", "confidence", "detector", "explanation"]],
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Download offline video report (CSV)",
                events.to_csv(index=False).encode("utf-8"),
                file_name="safeguard-video-review-flags.csv",
                mime="text/csv",
            )
        else:
            st.success("No supported offline visual observations were flagged in the sampled frames.")

        if evidence:
            st.subheader("Evidence pictures")
            frame_cols = st.columns(min(2, len(evidence)))
            for index, item in enumerate(evidence):
                with frame_cols[index % len(frame_cols)]:
                    st.image(item["frame"], caption=f"Original evidence · {item['timestamp_seconds']:.2f}s")
        ai_rows = st.session_state.get("demo_video_ai_review")
        if ai_rows is not None:
            provider = st.session_state.get("demo_video_ai_provider", "AI provider")
            st.subheader(f"{provider} visual review")
            if not ai_rows:
                st.info("Gemini did not identify a clear safety-event segment in this clip.")
            for row in ai_rows:
                priority = row["review_priority"].upper()
                start = row.get("start_seconds", row.get("timestamp_seconds", 0.0))
                end = row.get("end_seconds", start)
                time_label = f"{start:.2f}s–{end:.2f}s" if "end_seconds" in row else f"{start:.2f}s"
                st.markdown(f"**{time_label} · {row['event_type'].replace('_', ' ').title()} · {priority} event-review priority**")
                st.write(row["description"])
                st.caption(
                    f"Event review priority: {row.get('hazard_review_level', row['review_priority']).upper()} · "
                    f"Model estimate: {row['confidence_uncalibrated']:.2f} (uncalibrated) · "
                    "This is not a person-level risk score"
                )
                if row.get("visible_items"):
                    st.write("Visible items:", ", ".join(row["visible_items"]))
            st.download_button(
                "Download AI video review (JSON)",
                json.dumps(ai_rows, indent=2).encode("utf-8"),
                file_name="safeguard-ai-video-review.json",
                mime="application/json",
            )
        if result["truncated"]:
            st.warning("Processing limit reached: the full clip was not decoded. Try a shorter clip.")
        st.caption(result["limitations"])
        st.json({key: value for key, value in result.items() if key not in {"events", "sample_timestamps_seconds"}})
    if not _get_gemini_api_key() and not _get_huggingface_token():
        st.warning(
            "AI review needs GEMINI_API_KEY. Optional Hugging Face fallback needs both HF_TOKEN "
            "and HF_MODEL. Add them in Streamlit Cloud → App settings → Secrets, then reboot. "
            "Offline observations and evidence pictures work without API keys."
        )
    if evidence:
        st.caption(
            "Evidence pictures above are sampled directly from your uploaded clip. "
            "They may show people or objects, but the system does not assign dangerousness to individuals."
        )


def _render_incidents() -> None:
    incidents = st.session_state.demo_incidents
    st.subheader("Incident management · searchable records")
    st.caption("The current records are synthetic demonstration data.")
    if st.button("Regenerate deterministic sample incidents and sensors"):
        st.session_state.demo_incidents = generate_demo_incidents()
        st.session_state.demo_sensors = generate_demo_sensor_readings()
        st.session_state.demo_alerts = fuse_demo_signals(build_demo_signals(
            st.session_state.demo_incidents, st.session_state.demo_sensors
        ))
        st.session_state.pop("demo_model", None)
        st.session_state.pop("demo_metrics", None)
        st.session_state.pop("demo_holdout", None)
        st.rerun()
    area = st.selectbox("Filter area", ["All", *sorted(incidents["area_id"].unique())])
    category = st.selectbox("Filter category", ["All", *sorted(incidents["category"].unique())])
    timestamps = pd.to_datetime(incidents["timestamp"], utc=True)
    min_date, max_date = timestamps.min().date(), timestamps.max().date()
    date_range = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    start_date, end_date = (date_range[0], date_range[-1]) if isinstance(date_range, (tuple, list)) else (date_range, date_range)
    visible = filter_incidents(
        incidents, area_id=area, category=category, start_date=start_date, end_date=end_date
    )
    search_text = st.text_input(
        "Quick search",
        placeholder="Search area, category, or timestamp...",
        help="Searches the currently filtered synthetic incident records.",
    ).strip().lower()
    if search_text:
        searchable = (
            visible["area_id"].astype(str) + " " +
            visible["category"].astype(str) + " " +
            visible["timestamp"].astype(str)
        ).str.lower()
        visible = visible[searchable.str.contains(search_text, regex=False)]
    cols = st.columns(3)
    cols[0].metric("Matching records", len(visible))
    cols[1].metric("Areas", visible["area_id"].nunique() if not visible.empty else 0)
    cols[2].metric("Categories", visible["category"].nunique() if not visible.empty else 0)
    st.dataframe(visible, use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered incident CSV",
        visible.to_csv(index=False).encode("utf-8"),
        file_name="safeguard-filtered-incidents.csv",
        mime="text/csv",
    )
    with st.expander("Data quality and provenance report"):
        st.json(incident_quality_report(incidents))


def _render_alerts() -> None:
    st.subheader("Human-reviewed synthetic alerts")
    st.caption("Fusion preserves source signals and explanations; no alert authorizes consequential action.")
    alerts = st.session_state.demo_alerts
    if not alerts:
        st.info("No demo alerts yet.")
        return
    for index, alert in enumerate(alerts):
        with st.container(border=True):
            st.markdown(f"### {alert['event_category']} · {alert['area_id']}")
            _display_priority(alert["priority"])
            st.write(f"Status: **{alert['status']}** · Sources: {', '.join(alert['sources'])}")
            st.write(alert["explanation"])
            st.write(f"Recommendation: {alert['recommendation']}")
            with st.expander("Source signals and evidence"):
                st.json(alert["source_signals"])
            note = st.text_input("Human review note", key=f"demo-note-{alert['id']}")
            action = None
            if alert["status"] == "pending_verification":
                left, right = st.columns(2)
                if left.button("Verify", key=f"demo-verify-{alert['id']}"):
                    action = "verify"
                if right.button("Dismiss", key=f"demo-dismiss-{alert['id']}"):
                    action = "dismiss"
            elif alert["status"] == "verified":
                if st.button("Record demo response", key=f"demo-assign-{alert['id']}"):
                    action = "assign"
            elif alert["status"] == "action_assigned":
                if st.button("Resolve demo alert", key=f"demo-resolve-{alert['id']}"):
                    action = "resolve"
            if action:
                try:
                    st.session_state.demo_alerts[index] = transition_demo_alert(alert, action, note)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))


def _render_sensors() -> None:
    readings = st.session_state.demo_sensors
    st.subheader("Synthetic sensor monitoring")
    st.caption("Thresholds are illustrative; sensor anomalies require on-site verification.")
    selected_area = st.selectbox("Area", sorted(readings["area_id"].unique()))
    selected_metric = st.selectbox("Metric", sorted(readings["metric"].unique()))
    view = readings[
        (readings["area_id"] == selected_area) & (readings["metric"] == selected_metric)
    ].sort_values("observed_at")
    chart = view.set_index("observed_at")[["value"]]
    st.line_chart(chart)
    anomalies = view[view["anomaly"]]
    if anomalies.empty:
        st.success("No threshold anomaly in the selected synthetic series.")
    else:
        st.warning(f"{len(anomalies)} abnormal or invalid reading(s) in the selected series.")
        st.dataframe(
            anomalies[["observed_at", "sensor_id", "metric", "value", "critical", "explanation"]],
            use_container_width=True,
            hide_index=True,
        )
    with st.expander("All synthetic sensor readings"):
        st.dataframe(readings, use_container_width=True, hide_index=True)


def _render_model_center() -> None:
    st.subheader("Area-level model laboratory")
    st.warning(
        "Synthetic-data evaluation is a reproducible software demonstration, not evidence that crime "
        "can be accurately predicted in real settings."
    )
    if st.button("Train and evaluate baseline models"):
        with st.spinner("Training Poisson, Random Forest, CPU XGBoost and seasonal-naive baselines..."):
            try:
                _train_baseline()
            except (ValueError, ImportError) as exc:
                st.error(f"Model training failed: {exc}")
            else:
                st.success("Training and chronological holdout evaluation completed.")
    metrics = st.session_state.get("demo_metrics")
    if not metrics:
        st.info("No model has been trained in this session.")
        return
    cols = st.columns(3)
    cols[0].metric("Holdout MAE", f"{metrics['mae']:.3f}")
    cols[1].metric("Holdout RMSE", f"{metrics['rmse']:.3f}")
    cols[2].metric("Holdout area-days", metrics["test_records"])
    st.caption(f"Chronological holdout: {metrics['test_start']} to {metrics['test_end']}; {metrics['split']}.")
    comparison = pd.DataFrame(metrics["regression_comparisons"]).T
    st.subheader("Count-model baseline comparison")
    st.dataframe(comparison, use_container_width=True)
    holdout = st.session_state.demo_holdout
    st.subheader("Actual versus Poisson estimate")
    by_day = holdout.groupby("date")[["incident_count", "predicted"]].sum()
    st.line_chart(by_day)
    st.subheader("Residual analysis")
    st.bar_chart(holdout.groupby("date")["residual"].mean().rename("mean residual"))
    st.write({
        "target": metrics["target"],
        "training_data_synthetic": metrics["training_data_synthetic"],
        "coverage_assumption": metrics["coverage_assumption"],
        "occurrence_classifier": metrics["occurrence_classifier"]["logistic_regression"],
        "limitations": metrics["warning"],
    })
    forecasts = _forecast_frame()
    if not forecasts.empty:
        st.subheader("7-day synthetic area forecast")
        st.line_chart(forecasts.pivot(index="forecast_for", columns="area_id", values="estimated_incidents"))
        st.dataframe(forecasts, use_container_width=True, hide_index=True)
        st.caption("Forecasts are daily area-level estimates, not predictions about individuals or current incidents.")
    st.download_button(
        "Download holdout evaluation JSON",
        json.dumps(metrics, indent=2),
        file_name="safeguard-demo-evaluation.json",
        mime="application/json",
    )


def _render_settings() -> None:
    user = st.session_state.demo_user
    st.subheader("Demo identity and permissions")
    st.json(user)
    st.info(
        "This session is local to the Streamlit app. It has no administrator credentials, API token, "
        "database access, or destructive API permissions."
    )
    st.subheader("Data provenance")
    st.write("Synthetic incident rows:", len(st.session_state.demo_incidents))
    st.write("Synthetic sensor rows:", len(st.session_state.demo_sensors))
    st.write("Synthetic records are generated in memory and labeled `synthetic=true`.")



def _render_operations_reports() -> None:
    """Cross-module synthetic operations view with downloadable audit snapshot."""
    incidents = st.session_state.demo_incidents.copy()
    sensors = st.session_state.demo_sensors.copy()
    alerts = st.session_state.demo_alerts
    st.subheader("Operations intelligence & reporting")
    st.caption(
        "Unified view of the demonstration workspace. All records and analytics here are synthetic; "
        "this page is not a live emergency operations feed."
    )

    incidents["timestamp"] = pd.to_datetime(incidents["timestamp"], utc=True)
    sensors["observed_at"] = pd.to_datetime(sensors["observed_at"], utc=True)
    start = incidents["timestamp"].min().date()
    end = incidents["timestamp"].max().date()
    selected = st.date_input(
        "Reporting period",
        value=(start, end),
        min_value=start,
        max_value=end,
        key="operations_report_period",
    )
    start_date, end_date = (
        (selected[0], selected[-1]) if isinstance(selected, (tuple, list))
        else (selected, selected)
    )
    period = incidents[
        (incidents["timestamp"].dt.date >= start_date)
        & (incidents["timestamp"].dt.date <= end_date)
    ].copy()
    period_sensors = sensors[
        (sensors["observed_at"].dt.date >= start_date)
        & (sensors["observed_at"].dt.date <= end_date)
    ].copy()

    open_alerts = [a for a in alerts if a["status"] not in {"dismissed", "resolved"}]
    anomaly_count = int(period_sensors["anomaly"].sum())
    critical_count = int(period_sensors["critical"].sum())
    metrics = st.columns(4)
    metrics[0].metric("Incidents in period", len(period))
    metrics[1].metric("Areas covered", period["area_id"].nunique())
    metrics[2].metric("Sensor anomalies", anomaly_count)
    metrics[3].metric("Open demo alerts", len(open_alerts))

    left, right = st.columns(2)
    with left:
        st.markdown("**Daily incident trend**")
        daily = period.assign(day=period["timestamp"].dt.floor("D")).groupby("day").size()
        st.line_chart(daily.rename("incidents"))
    with right:
        st.markdown("**Incident mix by area and category**")
        mix = period.pivot_table(
            index="area_id", columns="category", values="timestamp",
            aggfunc="count", fill_value=0,
        )
        st.dataframe(mix, use_container_width=True)

    st.markdown("**Time-of-day distribution (UTC)**")
    if period.empty:
        st.info("No synthetic incident records exist in this reporting period.")
    else:
        hourly = period.assign(hour=period["timestamp"].dt.hour).groupby("hour").size()
        st.bar_chart(hourly.rename("records"))

    st.markdown("**Sensor anomaly register**")
    anomaly_rows = period_sensors[period_sensors["anomaly"]].copy()
    if anomaly_rows.empty:
        st.success("No anomalies in the selected synthetic sensor period.")
    else:
        st.dataframe(
            anomaly_rows[["observed_at", "area_id", "sensor_id", "metric", "value", "unit", "critical", "explanation"]],
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("**Alert lifecycle summary**")
    if alerts:
        alert_summary = pd.DataFrame(alerts).groupby(["priority", "status"]).size().unstack(fill_value=0)
        st.dataframe(alert_summary, use_container_width=True)
    else:
        st.info("No alerts are currently present.")

    report = {
        "report_name": "SafeGuard AI synthetic operations snapshot",
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "synthetic_data": True,
        "reporting_period_utc": {"start": str(start_date), "end": str(end_date)},
        "summary": {
            "incident_records": int(len(period)),
            "areas_covered": int(period["area_id"].nunique()) if not period.empty else 0,
            "sensor_anomalies": anomaly_count,
            "critical_sensor_anomalies": critical_count,
            "open_alerts": len(open_alerts),
        },
        "incidents": json.loads(period.to_json(orient="records", date_format="iso")),
        "sensor_anomalies": json.loads(anomaly_rows.to_json(orient="records", date_format="iso")),
        "alerts": alerts,
        "limitations": [
            "All records are synthetic demonstration data.",
            "Sensor anomalies and model outputs require human verification.",
            "No individual-level risk scoring, identity recognition, or automated enforcement.",
        ],
    }
    st.download_button(
        "Download complete operations snapshot (JSON)",
        json.dumps(report, indent=2, default=str).encode("utf-8"),
        file_name="safeguard-operations-snapshot.json",
        mime="application/json",
        type="primary",
    )
    st.download_button(
        "Download reporting-period incidents (CSV)",
        period.to_csv(index=False).encode("utf-8"),
        file_name="safeguard-period-incidents.csv",
        mime="text/csv",
    )



def _render_scenario_lab() -> None:
    """Interactive what-if analysis using historical synthetic area counts only."""
    from src.scenario import build_scenario_comparison

    incidents = st.session_state.demo_incidents.copy()
    st.subheader("Scenario Lab · what-if planning")
    st.warning(
        "This is a transparent what-if calculator over synthetic demo records, not a forecast, "
        "crime prediction, or operational recommendation. Change assumptions to explore how "
        "reported event volume would change mathematically."
    )
    areas = sorted(incidents["area_id"].dropna().unique().tolist())
    if not areas:
        st.info("No area data is available in this demo session.")
        return
    left, middle, right = st.columns(3)
    with left:
        area = st.selectbox("Area to explore", areas, key="scenario_area")
    with middle:
        lookback_days = st.selectbox("Historical baseline window", [7, 14, 30], index=1)
    with right:
        change_pct = st.slider("Hypothetical change in reported volume", -50, 200, 25, 5, format="%d%%")

    result = build_scenario_comparison(
        incidents, area_id=area, lookback_days=lookback_days,
        change_pct=change_pct, projection_days=7,
    )
    metrics = st.columns(4)
    metrics[0].metric("Baseline records", result["baseline_records"])
    metrics[1].metric("Baseline daily average", f"{result['baseline_daily_average']:.2f}")
    metrics[2].metric("Scenario daily average", f"{result['scenario_daily_average']:.2f}")
    metrics[3].metric("7-day scenario total", f"{result['scenario_total']:.1f}", delta=f"{result['change_pct']:+.0f}% vs baseline")

    st.markdown("**Baseline versus hypothetical scenario**")
    chart = pd.DataFrame({
        "Baseline average": [result["baseline_daily_average"]] * 7,
        "Scenario assumption": [result["scenario_daily_average"]] * 7,
    }, index=[f"Day {day}" for day in range(1, 8)])
    st.line_chart(chart)
    st.dataframe(pd.DataFrame([{
        "area": area,
        "baseline_window_days": lookback_days,
        "baseline_records": result["baseline_records"],
        "baseline_daily_average": result["baseline_daily_average"],
        "assumed_change_pct": change_pct,
        "scenario_daily_average": result["scenario_daily_average"],
        "scenario_7_day_total": result["scenario_total"],
        "data_type": "synthetic",
    }]), use_container_width=True, hide_index=True)

    st.markdown("**Historical category mix for the selected area**")
    area_rows = incidents[incidents["area_id"] == area].copy()
    category_counts = area_rows.groupby("category").size().sort_values(ascending=False)
    if category_counts.empty:
        st.info("No category records are available for this area.")
    else:
        st.bar_chart(category_counts.rename("synthetic records"))
    st.download_button(
        "Download scenario assumptions (JSON)",
        json.dumps({"synthetic": True, "area_id": area, **result,
                    "assumptions": {"lookback_days": lookback_days, "change_pct": change_pct}}, indent=2),
        file_name="safeguard-what-if-scenario.json",
        mime="application/json",
    )
    st.caption(
        "The scenario applies a user-selected percentage to the historical daily average. "
        "It does not account for causality, reporting bias, population exposure, interventions, "
        "or real-world conditions. No individual-level outputs are generated."
    )




def _render_system_diagnostics() -> None:
    """Show runtime, dependency, and synthetic-data health without exposing secrets."""
    from importlib.metadata import PackageNotFoundError, version

    st.subheader("System Diagnostics · runtime and data quality")
    st.caption("Read-only diagnostics for this Streamlit demo session. No secrets or API-key values are displayed.")
    packages = ["streamlit", "pandas", "numpy", "opencv-python-headless", "streamlit-webrtc", "scikit-learn", "xgboost-cpu"]
    package_rows = []
    for package in packages:
        try:
            installed = version(package)
            status = "Available"
        except PackageNotFoundError:
            installed = "Not installed"
            status = "Unavailable"
        package_rows.append({"dependency": package, "version": installed, "status": status})
    st.markdown("**Runtime dependencies**")
    st.dataframe(pd.DataFrame(package_rows), use_container_width=True, hide_index=True)

    incidents = st.session_state.demo_incidents
    sensors = st.session_state.demo_sensors
    quality = incident_quality_report(incidents)
    sensor_missing = int(sensors.isna().sum().sum()) if not sensors.empty else 0
    diagnostics = {
        "incident_quality": quality,
        "sensor_rows": int(len(sensors)),
        "sensor_missing_cells": sensor_missing,
        "alerts_in_session": int(len(st.session_state.demo_alerts)),
        "gemini_key_configured": bool(_get_gemini_api_key()),
        "huggingface_token_configured": bool(_get_huggingface_token()),
        "huggingface_model_configured": bool(os.getenv("HF_MODEL", "").strip()),
        "gemini_frame_model": os.getenv("SAFEGUARD_GEMINI_FRAME_MODEL", "gemini-2.5-flash"),
        "live_camera_dependency_available": any(row["dependency"] == "streamlit-webrtc" and row["status"] == "Available" for row in package_rows),
        "synthetic_demo_data": True,
    }
    cols = st.columns(4)
    cols[0].metric("Incident rows", quality["rows"])
    cols[1].metric("Missing timestamps", quality["missing_timestamps"] if quality["missing_timestamps"] is not None else "N/A")
    cols[2].metric("Invalid coordinates", quality["invalid_coordinates"] if quality["invalid_coordinates"] is not None else "N/A")
    cols[3].metric("Sensor missing cells", sensor_missing)
    if quality["missing_columns"]:
        st.error("Incident schema is missing required fields: " + ", ".join(quality["missing_columns"]))
    elif quality["missing_timestamps"] or quality["invalid_coordinates"]:
        st.warning("Data quality checks found records that should be reviewed.")
    else:
        st.success("Basic incident schema, timestamp, and coordinate checks passed for the current synthetic dataset.")
    st.markdown("**Configuration status**")
    st.json({key: value for key, value in diagnostics.items() if key not in {"incident_quality"}})
    st.download_button(
        "Download diagnostics report (JSON)",
        json.dumps(diagnostics, indent=2, default=str),
        file_name="safeguard-system-diagnostics.json",
        mime="application/json",
    )
    st.caption("A configured provider key only indicates that a value exists; it does not verify network access, quota, model availability, or successful inference.")


def render_demo() -> None:
    _initialize_demo_data()
    st.title("SafeGuard AI · Demonstration")
    st.warning(
        "DEMO MODE — synthetic/test data only. No API is called, and no real incident or sensor records are changed.",
        icon="🧪",
    )
    st.sidebar.success("DEMO MODE")
    st.sidebar.caption("User: demo-operator · limited demo permissions")
    page = st.sidebar.radio("Command center", PAGES)
    renderers = {
        "Main Dashboard": _render_dashboard,
        "Geographic Intelligence": _render_geographic,
        "Video Intelligence": _render_video,
        "Live Camera": _render_live_camera,
        "Incident Management": _render_incidents,
        "Alert Management": _render_alerts,
        "Sensor Monitoring": _render_sensors,
        "AI Model Center": _render_model_center,
        "Settings and Security": _render_settings,
        "Operations & Reports": _render_operations_reports,
        "Scenario Lab": _render_scenario_lab,
        "System Diagnostics": _render_system_diagnostics,
    }
    renderers[page]()


if __name__ == "__main__":
    st.set_page_config(page_title="SafeGuard AI Demo", page_icon="🛡️", layout="wide")
    render_demo()
