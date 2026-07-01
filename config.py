import os
from pathlib import Path

# Base Directory
BASE_DIR = Path(__file__).resolve().parent

# Directory definitions
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = BASE_DIR / "models"

# Ensure directories exist
for directory in [UPLOADS_DIR, OUTPUTS_DIR, SCREENSHOTS_DIR, ASSETS_DIR, MODELS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Database Configuration
DATABASE_FILE = BASE_DIR / "traffic_monitoring.db"

# YOLOv8 Configuration
AVAILABLE_MODELS = {
    "YOLOv8n (Nano - Fastest)": "yolov8n.pt",
    "YOLOv8s (Small - Balanced)": "yolov8s.pt",
    "YOLOv8m (Medium - Accurate)": "yolov8m.pt"
}
DEFAULT_MODEL = "yolov8s.pt"

# Object Detection Classes (Filtering COCO classes for Traffic Monitoring)
# COCO classes: 0: person, 1: bicycle, 2: car, 3: motorcycle, 5: bus, 7: truck, 9: traffic light
TARGET_CLASSES = [0, 1, 2, 3, 5, 7, 9]

CLASS_NAMES = {
    0: "Person",
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
    9: "Traffic Signal"
}

# Emergency Vehicle Detection
EMERGENCY_VEHICLE_KEYWORDS = ["ambulance", "fire truck", "police", "emergency"]

# Speed & Tracking Configuration
# Calibration factor: meters per pixel (example approximation for speed estimation)
CALIBRATION_FACTOR = 0.05
# Default FPS assumption if stream FPS cannot be read
DEFAULT_FPS = 30.0

# Violation Thresholds
SPEED_LIMIT_KMH = 60.0 # km/h

# Traffic Congestion Thresholds (Vehicles per minute or density percentage)
CONGESTION_LOW_MAX = 15       # up to 15 vehicles/min -> Low Traffic
CONGESTION_MODERATE_MAX = 35  # up to 35 vehicles/min -> Moderate Traffic
# > 35 -> Heavy Traffic

# UI Settings
APP_TITLE = "Intelligent Traffic Monitoring System"
APP_ICON = "🚦"
