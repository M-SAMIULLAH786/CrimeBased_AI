import os
import sys
from pathlib import Path

# Streamlit executes this file from its own directory; add the repository root
# so absolute imports such as dashboard.demo and src.demo resolve on Cloud.
REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import pandas as pd
import requests
import streamlit as st

from dashboard.mode import demo_mode_enabled

API_URL = os.getenv("SAFEGUARD_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="SafeGuard AI", page_icon="🛡️", layout="wide")

demo_mode_setting = os.getenv("SAFEGUARD_DEMO_MODE")
if demo_mode_setting is None:
    try:
        demo_mode_setting = st.secrets.get("SAFEGUARD_DEMO_MODE")
    except (FileNotFoundError, KeyError):
        demo_mode_setting = None

# Public Streamlit deployment defaults to the standalone demo unless explicitly disabled.
if demo_mode_setting is None:
    demo_mode_setting = "true"

if demo_mode_enabled(demo_mode_setting):
    from dashboard.demo import render_demo

    render_demo()
    st.stop()

st.title("SafeGuard AI")
st.caption("Area-level public-safety analytics · Human-reviewed alerts · Local-first prototype")


def api(method: str, path: str, **kwargs):
    headers = kwargs.pop("headers", {})
    headers["Authorization"] = f"Bearer {st.session_state.token}"
    try:
        response = requests.request(method, f"{API_URL}{path}", headers=headers, timeout=15, **kwargs)
    except requests.RequestException as exc:
        st.error(f"API unavailable: {exc}")
        return None
    if not response.ok:
        try:
            message = response.json().get("detail", response.text)
        except ValueError:
            message = response.text
        st.error(f"{response.status_code}: {message}")
        return None
    return response.json() if response.content else {}


if "token" not in st.session_state:
    with st.form("login"):
        st.subheader("Sign in")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        try:
            response = requests.post(
                f"{API_URL}/api/auth/token",
                json={"username": username, "password": password},
                timeout=10,
            )
            response.raise_for_status()
            st.session_state.token = response.json()["access_token"]
            st.rerun()
        except requests.RequestException:
            st.error("Sign-in failed. Check the API address and credentials.")
    st.stop()

pages = [
    "Dashboard", "Geographic Intelligence", "Live Monitoring",
    "Incident Management", "Alert Management", "Sensor Monitoring",
    "AI Model Center", "Settings and Security",
]
page = st.sidebar.radio("Navigation", pages)
st.sidebar.caption(f"API: {API_URL}")
if st.sidebar.button("Sign out"):
    del st.session_state["token"]
    st.rerun()

if page == "Dashboard":
    data = api("GET", "/api/dashboard")
    if data:
        cols = st.columns(4)
        for col, label, key in zip(
            cols,
            ["Incidents recorded", "Open alerts", "Sensor anomalies", "Configured cameras"],
            ["incident_count", "active_alert_count", "sensor_anomaly_count", "configured_camera_count"],
        ):
            col.metric(label, data[key])
        st.info(data["model_health"])
        st.subheader("Recent alerts")
        st.dataframe(pd.DataFrame(data["recent_alerts"]), use_container_width=True)
        st.subheader("Recent incidents")
        st.dataframe(pd.DataFrame(data["recent_incidents"]), use_container_width=True)

elif page == "Geographic Intelligence":
    incidents = api("GET", "/api/incidents")
    predictions = api("GET", "/api/predictions")
    if incidents is not None:
        st.warning("Points are supplied incident coordinates, not validated hotspots. Synthetic records are labeled.")
        frame = pd.DataFrame(incidents)
        if not frame.empty and {"latitude", "longitude"}.issubset(frame.columns):
            import folium
            from html import escape
            from streamlit_folium import st_folium

            frame = frame.dropna(subset=["latitude", "longitude"])
            if not frame.empty:
                geo_map = folium.Map(
                    location=[float(frame["latitude"].mean()), float(frame["longitude"].mean())],
                    zoom_start=11,
                )
                for row in frame.itertuples():
                    label = escape(f"{row.category} · {row.area_id} · synthetic={row.synthetic}")
                    folium.CircleMarker(
                        [row.latitude, row.longitude], radius=5, fill=True,
                        popup=folium.Popup(label, max_width=300),
                    ).add_to(geo_map)
                st_folium(geo_map, use_container_width=True, height=500)
            st.dataframe(frame, use_container_width=True)
        st.subheader("Stored area-level estimates")
        st.dataframe(pd.DataFrame(predictions or []), use_container_width=True)

elif page == "Live Monitoring":
    cameras = api("GET", "/api/cameras")
    st.dataframe(pd.DataFrame(cameras or []), use_container_width=True)
    st.warning(
        "Live streams are not connected. Only clips explicitly uploaded by an operator are analyzed; "
        "configured URLs are never opened."
    )
    with st.expander("Configure explicitly authorized camera metadata"):
        with st.form("camera"):
            name = st.text_input("Camera name")
            area_id = st.text_input("Area ID")
            stream_url = st.text_input("Authorized stream URL")
            categories = st.multiselect("Configured categories", ["smoke", "fire", "road_collision", "person_fall", "physical_altercation"])
            authorized = st.checkbox("I confirm this camera and stream are authorized")
            add_camera = st.form_submit_button("Save configuration")
        if add_camera:
            result = api("POST", "/api/cameras", json={
                "name": name, "area_id": area_id, "stream_url": stream_url,
                "enabled_categories": categories, "authorized": authorized,
            })
            if result:
                st.success(f"Saved metadata; status: {result['status']}")
                st.rerun()
    st.subheader("Offline uploaded-clip processing")
    st.caption(
        "The fallback measures sampled-frame visual change only. It has no safety event detector, "
        "does not infer danger/safety, and does not create alerts."
    )
    authorized_cameras = [camera for camera in (cameras or []) if camera["authorized"]]
    camera_options = {"Unassociated clip": None}
    camera_options.update({f"{camera['name']} · {camera['area_id']}": camera["id"] for camera in authorized_cameras})
    selected_camera = st.selectbox("Associated authorized camera record", list(camera_options))
    video = st.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv"])
    if video and st.button("Process uploaded clip offline"):
        camera_id = camera_options[selected_camera]
        path = f"/api/cameras/{camera_id}/analyze" if camera_id else "/api/video/analyze"
        result = api("POST", path, files={"file": (video.name, video.getvalue(), video.type or "application/octet-stream")})
        if result:
            st.json(result)
    if authorized_cameras:
        history_camera = st.selectbox(
            "Processed-clip history",
            authorized_cameras,
            format_func=lambda camera: f"{camera['name']} · {camera['area_id']}",
            key="camera-history",
        )
        history = api("GET", f"/api/cameras/{history_camera['id']}/events")
        st.dataframe(pd.DataFrame(history or []), use_container_width=True)

elif page == "Incident Management":
    records = api("GET", "/api/incidents")
    st.dataframe(pd.DataFrame(records or []), use_container_width=True)
    with st.expander("Submit incident report"):
        with st.form("incident"):
            category = st.selectbox("Category", ["theft", "traffic", "property", "other"])
            area_id = st.text_input("Area ID")
            description = st.text_area("Description (avoid personal information)")
            incident_date = st.date_input("Observed date")
            incident_time = st.time_input("Observed time")
            latitude = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=0.0)
            longitude = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=0.0)
            synthetic = st.checkbox("This is synthetic test data")
            submit = st.form_submit_button("Submit report")
        if submit:
            result = api("POST", "/api/incidents", json={
                "category": category, "area_id": area_id, "description": description,
                "occurred_at": pd.Timestamp.combine(incident_date, incident_time).tz_localize("UTC").isoformat(),
                "latitude": latitude, "longitude": longitude,
                "synthetic": synthetic,
            })
            if result:
                st.success(f"Incident report recorded: {result['id']}")
                st.rerun()

elif page == "Alert Management":
    alerts = api("GET", "/api/alerts")
    if alerts:
        for alert in alerts:
            with st.container(border=True):
                st.subheader(f"{alert['event_category']} · {alert['priority']} · {alert['status']}")
                st.write(f"Area: `{alert['area_id']}` | Source: {alert['source']} | Confidence: {alert['confidence']}")
                st.write(alert["explanation"])
                st.write(f"Recommended response: {alert['recommendation']}")
                if alert["status"] == "pending_verification":
                    note = st.text_input("Operator note", key=f"note-{alert['id']}")
                    left, right = st.columns(2)
                    if left.button("Verify", key=f"verify-{alert['id']}"):
                        result = api("POST", f"/api/alerts/{alert['id']}/verify", json={"decision": "verified", "note": note or "Reviewed by operator."})
                        if result:
                            st.rerun()
                    if right.button("Dismiss", key=f"dismiss-{alert['id']}"):
                        result = api("POST", f"/api/alerts/{alert['id']}/verify", json={"decision": "dismissed", "note": note or "Dismissed after review."})
                        if result:
                            st.rerun()
                elif alert["status"] == "verified":
                    action_note = st.text_input("Response action", key=f"action-{alert['id']}")
                    if st.button("Assign response", key=f"assign-{alert['id']}"):
                        result = api("POST", f"/api/alerts/{alert['id']}/assign", json={"action": action_note or "Human-reviewed response assigned."})
                        if result:
                            st.rerun()
                elif alert["status"] == "action_assigned":
                    note = st.text_input("Resolution note", key=f"resolve-note-{alert['id']}")
                    if st.button("Resolve", key=f"resolve-{alert['id']}"):
                        result = api("POST", f"/api/alerts/{alert['id']}/resolve", json={"resolution_note": note or "Response completed."})
                        if result:
                            st.rerun()
    else:
        st.info("No alerts recorded.")
    with st.expander("Submit a safety signal for human review"):
        with st.form("signal"):
            category = st.selectbox("Event category", ["emergency", "fire", "smoke", "road_collision", "physical_altercation", "historical_advisory", "other"])
            area_id = st.text_input("Area ID")
            source = st.selectbox("Source", ["incident_report", "sensor", "emergency_report", "camera", "historical_advisory"])
            explanation = st.text_area("Evidence/limitations")
            submit_signal = st.form_submit_button("Create review alert")
        if submit_signal:
            result = api("POST", "/api/alerts", json={
                "event_category": category, "area_id": area_id, "source": source,
                "explanation": explanation or "Operator-submitted signal; requires human verification.",
                "verified": False, "evidence": [],
            })
            if result:
                st.success(f"Alert {result['id']} created.")
                st.rerun()

elif page == "Sensor Monitoring":
    readings = api("GET", "/api/sensors")
    frame = pd.DataFrame(readings or [])
    if not frame.empty:
        frame["observed_at"] = pd.to_datetime(frame["observed_at"])
        st.line_chart(frame.set_index("observed_at")["value"])
        st.dataframe(frame, use_container_width=True)
    else:
        st.info("No sensor readings recorded.")
    with st.form("sensor"):
        sensor_id = st.text_input("Sensor ID")
        area_id = st.text_input("Area ID")
        metric = st.selectbox("Metric", ["smoke", "temperature_c", "lighting_lux", "security_equipment"])
        value = st.number_input("Reading", value=0.0)
        unit = st.text_input("Unit")
        submit_sensor = st.form_submit_button("Record reading")
    if submit_sensor:
        result = api("POST", "/api/sensors", json={
            "sensor_id": sensor_id, "area_id": area_id, "metric": metric, "value": value, "unit": unit,
        })
        if result:
            st.success(result["explanation"])
            st.rerun()

elif page == "AI Model Center":
    status = api("GET", "/api/models/status")
    if status:
        st.dataframe(pd.DataFrame(status["models"]), use_container_width=True)
        for evaluation in status["evaluations"]:
            st.write(evaluation)
    st.caption("No video-event performance metrics are available because no event detector is installed/evaluated.")
    predictions = api("GET", "/api/predictions")
    areas = sorted({row["area_id"] for row in (api("GET", "/api/incidents") or [])})
    if areas:
        area_id = st.selectbox("Request model estimate for an existing area", areas)
        if st.button("Request advisory estimate"):
            result = api("POST", "/api/predict", json={"area_id": area_id})
            if result:
                st.json(result)

elif page == "Settings and Security":
    st.subheader("Access audit")
    audit = api("GET", "/api/audit")
    st.dataframe(pd.DataFrame(audit or []), use_container_width=True)
    st.info("Camera stream access is not implemented. Data retention is currently operator-managed; avoid uploading personal or sensitive data.")
