import os
import cv2
import tempfile
import streamlit as st
import time
from config import AVAILABLE_MODELS, DEFAULT_MODEL, UPLOADS_DIR, CALIBRATION_FACTOR
from detection.detector import TrafficDetector
from detection.tracker import TrafficTracker
from detection.speed import SpeedEstimator
from detection.counter import TrafficCounter
from detection.accident_detector import AnomalyDetector
from ocr.plate_reader import PlateReader
from analytics.heatmap import TrafficHeatmap

st.set_page_config(page_title="Live Monitoring Dashboard", page_icon="🚦", layout="wide")

st.title("🚦 Intelligent Traffic Monitoring System - Live Dashboard")
st.markdown("Demo-ready real-time AI detection, multi-object tracking, speed categorization, ANPR, and possible collision verification.")

# --- Sidebar Configuration ---
st.sidebar.header("⚙ System Configuration")

# Model selection
selected_model_label = st.sidebar.selectbox("Select YOLOv8 Model", list(AVAILABLE_MODELS.keys()), index=1)
selected_model_weight = AVAILABLE_MODELS[selected_model_label]

# Input source selection
input_source_type = st.sidebar.radio("Select Input Source", ["Upload Video", "Live Webcam", "CCTV RTSP Stream"])

video_path = None
if input_source_type == "Upload Video":
    uploaded_file = st.sidebar.file_uploader("Upload Traffic Video", type=["mp4", "avi", "mov"])
    if uploaded_file:
        temp_video_path = UPLOADS_DIR / uploaded_file.name
        with open(temp_video_path, "wb") as f:
            f.write(uploaded_file.read())
        video_path = str(temp_video_path)
elif input_source_type == "Live Webcam":
    cam_id = st.sidebar.selectbox("Select Webcam ID", [0, 1, 2], index=0)
    video_path = cam_id
elif input_source_type == "CCTV RTSP Stream":
    rtsp_url = st.sidebar.text_input("Enter RTSP Stream URL", value="rtsp://username:password@ip:port/stream")
    video_path = rtsp_url

# --- Optional Perspective Calibration Mode (PART 1 E) ---
st.sidebar.markdown("---")
st.sidebar.header("📐 Perspective Calibration Mode")
is_calibrated = st.sidebar.checkbox("Enable Road Calibration Mode", value=False)
meters_per_pixel = CALIBRATION_FACTOR

if is_calibrated:
    st.sidebar.info("Calibration Mode Active: Exact km/h speeds will be computed.")
    real_distance_meters = st.sidebar.number_input("Real Distance Between Reference Points (Meters)", min_value=1.0, value=25.0, step=1.0)
    pixel_distance_points = st.sidebar.number_input("Measured Distance on Screen (Pixels)", min_value=10.0, value=500.0, step=10.0)
    meters_per_pixel = real_distance_meters / pixel_distance_points
    st.sidebar.write(f"**Calculated Factor:** `{meters_per_pixel:.4f} m/px`")
else:
    st.sidebar.warning("Uncalibrated Mode: Speeds will be classified as Slow / Normal / Fast / Overspeeding.")

st.sidebar.markdown("---")
# Traffic Light simulation/override
traffic_light_status = st.sidebar.radio("Simulated Traffic Light Status", ["Green", "Red"], index=0)

start_button = st.sidebar.button("🚀 Start System", use_container_width=True)
stop_button = st.sidebar.button("⏹ Stop System", use_container_width=True)

# --- Layout ---
col1, col2, col3, col4 = st.columns(4)
metric_cars = col1.empty()
metric_bikes = col2.empty()
metric_trucks = col3.empty()
metric_peds = col4.empty()

col_vpm, col_speed, col_density, col_status = st.columns(4)
metric_vpm = col_vpm.empty()
metric_speed = col_speed.empty()
metric_density = col_density.empty()
metric_status = col_status.empty()

# Alert & Feed Container
alert_container = st.empty()
video_container = st.empty()

# Heatmap Toggle
show_heatmap = st.sidebar.checkbox("🔥 Show Real-Time Heatmap Overlay", value=False)

if "running" not in st.session_state:
    st.session_state.running = False

if start_button:
    st.session_state.running = True
if stop_button:
    st.session_state.running = False

if st.session_state.running and video_path is not None:
    # Initialize components
    with st.spinner("Initializing YOLOv8 AI, DeepSORT Tracker & EasyOCR..."):
        detector = TrafficDetector(model_name=selected_model_weight)
        tracker = TrafficTracker()
        speed_estimator = SpeedEstimator()
        counter = TrafficCounter()
        anomaly_detector = AnomalyDetector()
        plate_reader = PlateReader()
        heatmap_generator = TrafficHeatmap()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error(f"Failed to open input source: {video_path}")
        st.session_state.running = False

    while st.session_state.running and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.info("Video stream ended.")
            break

        # Resize for consistent processing
        frame = cv2.resize(frame, (1280, 720))

        # 1. Detection
        detections = detector.detect(frame)

        # 2. Tracking
        tracks = tracker.update(detections, frame)

        # 3. Speed Estimation (Passing calibration parameters - PART 1)
        tracks = speed_estimator.estimate_speed(tracks, frame, is_calibrated=is_calibrated, meters_per_pixel=meters_per_pixel)

        # 4. Counting & Violations
        counts, counter_alerts = counter.count_and_check_violations(tracks, frame, traffic_light_status)

        # 5. Congestion & Collision Detection (Passing traffic light status - PART 2 & 3)
        congestion_data, accident_alerts, confirmed_collision_boxes = anomaly_detector.detect_accidents_and_congestion(tracks, frame, traffic_light_status)

        # 6. ANPR License Plate Recognition
        plates = plate_reader.recognize_plates(tracks, frame)

        # 7. Heatmap Update
        heatmap_generator.update(tracks, frame.shape)

        # --- Visual Overlay & Annotations ---
        display_frame = frame
        if show_heatmap:
            display_frame = heatmap_generator.get_heatmap_overlay(frame)

        # Draw Confirmed Collision Markers prominently (PART 4)
        for bbox, label in confirmed_collision_boxes:
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 4) # Thick Red Box
            cv2.rectangle(display_frame, (x1, y1 - 35), (x1 + 450, y1), (0, 0, 255), -1) # Red Title Banner
            cv2.putText(display_frame, label, (x1 + 5, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Draw Tracks & Info (PART 1 F & E)
        for track in tracks:
            bbox = track["bbox"]
            track_id = track["track_id"]
            cls_name = track["class_name"]
            speed_display = track.get("speed_display", "Speed: N/A")
            is_emergency = track.get("is_emergency", False)

            x1, y1, x2, y2 = map(int, bbox)
            color = (0, 255, 0)
            if is_emergency:
                color = (0, 0, 255) # Red for emergency
            elif cls_name == "Person":
                color = (255, 255, 0) # Cyan for person

            # Draw bounding box
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)

            # Label displaying Vehicle ID, Speed/Category, and Confidence Score
            label = f"{cls_name} #{track_id} | {speed_display}"
            cv2.putText(display_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Draw trajectory trail
            path = track["path"]
            for i in range(1, len(path)):
                cv2.line(display_frame, path[i-1], path[i], (0, 255, 255), 2)

        # Update Streamlit Metrics
        metric_cars.metric("Cars", counts["Cars"])
        metric_bikes.metric("Bikes", counts["Bikes"])
        metric_trucks.metric("Trucks & Buses", counts["Trucks"] + counts["Buses"])
        metric_peds.metric("Pedestrians", counts["Pedestrians"])

        metric_vpm.metric("Vehicles / Min", congestion_data["vehicles_per_minute"])
        metric_speed.metric("Avg Speed", f"{congestion_data['average_speed']} km/h" if is_calibrated else "N/A (Uncalibrated)")
        metric_density.metric("Road Density", f"{congestion_data['density_percentage']}%")
        
        status_color = "🟢" if congestion_data["status"] == "Low Traffic" else ("🟡" if congestion_data["status"] == "Moderate Traffic" else "🔴")
        metric_status.metric("Traffic Status", f"{status_color} {congestion_data['status']}")

        # Render Alerts
        all_alerts = counter_alerts + accident_alerts
        if all_alerts:
            alert_html = "<div style='padding: 10px; background-color: #ff4b4b; color: white; border-radius: 5px; margin-bottom: 10px;'>"
            for al in all_alerts:
                alert_html += f"<b>{al}</b><br>"
            alert_html += "</div>"
            alert_container.markdown(alert_html, unsafe_allow_html=True)
        else:
            alert_container.empty()

        # Render Frame
        display_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        video_container.image(display_rgb, channels="RGB", use_container_width=True)

        # Short sleep to prevent UI freeze
        time.sleep(0.02)

    cap.release()
elif not st.session_state.running:
    st.info("👈 Use the sidebar to configure the AI model, calibrate road perspective, and click 'Start System'.")
