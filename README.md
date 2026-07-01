# 🚦 Intelligent Traffic Monitoring System (ITMS)

A production-ready **Intelligent Traffic Monitoring System** built with **Python, OpenCV, YOLOv8, DeepSORT, Streamlit, FastAPI, EasyOCR, and SQLite**.

---

## 🌟 Core Features

### 1. Multiple Input Sources
- **Video Upload**: Supports `.mp4`, `.avi`, `.mov` traffic video files.
- **Live Webcam**: Access system webcams or external USB cameras directly.
- **RTSP Streams**: Direct compatibility with CCTV IP camera feeds (`rtsp://username:password@ip:port/stream`).

### 2. Real-Time Object Detection & Emergency Vehicle Classification
- **YOLOv8 AI Engine**: Selectable weights (`YOLOv8n`, `YOLOv8s`, `YOLOv8m`) for scalable CPU/GPU performance.
- **Target Classes**: Accurately detects `Cars`, `Motorcycles`, `Buses`, `Trucks`, `Pedestrians`, `Bicycles`, and `Traffic Signals`.
- **Emergency Vehicles**: Intelligent heuristic color/lighting profile analysis to classify `Ambulances`, `Fire Trucks`, and `Police Vehicles`.

### 3. Multi-Object Tracking & Virtual Line Counting
- **DeepSORT Integration**: Assigns unique, persistent tracking IDs (`Car #14`, `Person #3`).
- **Bi-Directional Counting**: Sets virtual counting lines to tally vehicles entering and exiting the monitored zone.

### 4. Speed Detection & Violation Logging
- **Trajectory Calibration**: Uses pixel displacement and configurable calibration factors (`m/pixel`) to calculate real-time speeds (`72 km/h`).
- **Automatic Infraction Logging**: Detects and records **Over Speeding**, **Wrong Direction**, **Red Light Crossing**, and **Illegal Parking**.
- **Evidence Vault**: Automatically stores bounding-box annotated evidence screenshots in `screenshots/` and logs details to SQLite.

### 5. ANPR License Plate Recognition
- **EasyOCR Pipeline**: Automatically crops vehicle license plate regions, applies bilateral contrast enhancement filters, and extracts alphanumeric characters (e.g., `MH12AB1234`).

### 6. Analytics & Executive Reports
- **Dynamic Charts**: Interactive Plotly bar, pie, and line graphs charting hourly traffic trends, peak rush hours, and vehicle density.
- **Congestion Classification**: Real-time evaluation of vehicles per minute (VPM) to categorize traffic as `Low`, `Moderate`, or `Heavy`.
- **Report Download Center**: Generate and download professional **Executive PDF Reports** (powered by ReportLab), multi-sheet **Excel Workbooks**, and **CSV Tables**.

---

## 📂 Folder Structure

```text
traffic-monitoring-system
│
├── app.py                   # Main Streamlit app landing page
├── requirements.txt         # Package dependencies
├── config.py                # System settings and threshold constants
│
├── models/                  # YOLOv8 weight directory
│
├── detection/
│     ├── detector.py        # YOLOv8 object detection & emergency classifier
│     ├── tracker.py         # DeepSORT multi-object tracking
│     ├── speed.py           # Real-time speed estimation
│     ├── counter.py         # Virtual line counting & violation detection
│     └── accident_detector.py # Congestion status & accident anomaly detection
│
├── ocr/
│     └── plate_reader.py    # EasyOCR ANPR license plate recognition
│
├── analytics/
│     ├── heatmap.py         # Accumulation buffer for traffic heatmaps
│     ├── reports.py         # PDF, Excel, and CSV export generation
│     └── statistics.py      # Pandas aggregation & Plotly chart logic
│
├── database/
│     └── database.py        # SQLite tables, insert methods, and query wrappers
│
├── pages/
│     ├── dashboard.py       # Live monitoring feed & AI control panel
│     ├── analytics.py       # Charts, trends, and peak hour analysis
│     ├── violations.py      # Infraction database & evidence gallery
│     └── reports.py         # ANPR search system & downloadable reports
│
├── assets/                  # Supporting UI assets
├── uploads/                 # Video upload storage
├── outputs/                 # Exported PDF, Excel, and CSV directory
└── screenshots/             # Violation evidence image vault
```

---

## 🚀 Setup & Installation Instructions

### Option 1: Local Virtual Environment

1. **Clone/Navigate to the Project Directory**:
   ```bash
   cd traffic-monitoring-system
   ```

2. **Create and Activate a Virtual Environment** (Recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Application**:
   ```bash
   streamlit run app.py
   ```

---

### Option 2: Docker & Docker Compose

The system includes a fully configured `Dockerfile` and `docker-compose.yml` ready for containerized execution.

1. **Build and Launch via Docker Compose**:
   ```bash
   docker-compose up --build
   ```

2. **Access the Dashboard**:
   Open your browser and navigate to:
   ```text
   http://localhost:8501
   ```

---

## ⚙ Technology Stack

- **Computer Vision**: OpenCV (`opencv-python-headless`), Ultralytics YOLOv8, DeepSORT (`deep-sort-realtime`), EasyOCR.
- **Data & Visualizations**: Pandas, Plotly Express, Plotly Graph Objects.
- **Export & Reporting**: ReportLab (PDF), OpenPyXL (Excel).
- **Frontend & Storage**: Streamlit, FastAPI, SQLite3.
