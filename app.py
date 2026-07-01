import streamlit as st

st.set_page_config(
    page_title="Intelligent Traffic Monitoring System",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🚦 Intelligent Traffic Monitoring System")
st.subheader("State-of-the-Art Computer Vision & AI Traffic Flow Management")

st.markdown("""
Welcome to the **Intelligent Traffic Monitoring System (ITMS)**. This platform provides real-time traffic analysis, multi-object tracking, speed detection, ANPR license plate recognition, violation flagging, and executive reporting.

---

### 🌟 System Capabilities & Navigation

👈 **Use the sidebar to navigate across the specialized operational modules:**

#### 1. 🚦 [Live Dashboard](dashboard)
- **Multi-Source Inputs**: Upload video files (`.mp4`, `.avi`, `.mov`), connect live webcams, or enter CCTV RTSP streams (`rtsp://...`).
- **YOLOv8 AI Detection**: Real-time bounding box detection for Cars, Motorcycles, Buses, Trucks, Pedestrians, Bicycles, and Emergency Vehicles.
- **DeepSORT Tracking**: Persistent unique ID assignment (`Car #14`, `Bus #8`) with entry/exit timestamps and path tracking.
- **Speed Estimation**: Pixel displacement calibration to calculate real-time speeds (`72 km/h`) and flag over-speeding vehicles.
- **Virtual Line Counting**: Counts entering and exiting vehicles and pedestrians.

#### 2. 📊 [Traffic Flow Analytics](analytics)
- **Hourly Trends**: Inspect peak traffic rush hours and time-series volume graphs.
- **Density & Distribution**: View pie charts and bar charts comparing vehicle types and total volume.
- **Congestion Monitoring**: Algorithmic classification into `Low Traffic`, `Moderate Traffic`, or `Heavy Traffic`.

#### 3. ⚠ [Violations Database](violations)
- **Infraction Logging**: Review logged instances of Over Speeding, Wrong Direction, Red Light Crossing, and Illegal Parking.
- **Evidence Vault**: Inspect automatically captured bounding-box evidence screenshots for law enforcement or ticketing.

#### 4. 📑 [ANPR Search & Reports](reports)
- **License Plate Lookup**: EasyOCR powered Automatic Number Plate Recognition (ANPR). Search full or partial license plates (e.g., `MH12AB1234`).
- **Report Download Center**: Instantly generate and download professional **Executive PDF Reports** (via ReportLab), multi-sheet **Excel Workbooks**, and **CSV Tables**.

---

### ⚙ Technology Stack
- **Computer Vision**: OpenCV, Ultralytics YOLOv8, DeepSORT (`deep-sort-realtime`), EasyOCR.
- **Backend & Data**: Streamlit, FastAPI, SQLite, Pandas, Plotly, ReportLab, OpenPyXL.
- **Deployment**: Fully modular architecture ready for local execution or Docker containerization on CPU & GPU.
""")

st.info("👈 Select **dashboard** in the sidebar to configure your video feed and start the AI engine!")
