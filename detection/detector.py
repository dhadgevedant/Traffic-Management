import cv2
import numpy as np
from ultralytics import YOLO
from config import TARGET_CLASSES, CLASS_NAMES, MODELS_DIR

class TrafficDetector:
    def __init__(self, model_name: str = "yolov8s.pt", conf_threshold: float = 0.45):
        """Initializes the YOLOv8 object detector with strict confidence thresholds to eliminate false positives."""
        model_path = MODELS_DIR / model_name
        self.conf_threshold = conf_threshold
        try:
            self.model = YOLO(str(model_path))
        except Exception:
            self.model = YOLO(model_name)

    def detect(self, frame: np.ndarray):
        """
        Runs object detection on the input frame with rigorous confidence filtering.
        Returns a list of detections suitable for DeepSORT tracking:
        [([x, y, w, h], confidence, class_id, class_name, is_emergency)]
        """
        results = self.model(frame, verbose=False)
        detections = []

        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])

                # Dynamic confidence thresholding: require higher confidence for pedestrians and small objects
                min_conf = self.conf_threshold
                if cls_id == 0: # Person
                    min_conf = 0.55
                elif cls_id in [1, 3]: # Bicycle, Motorcycle
                    min_conf = 0.50

                if cls_id in TARGET_CLASSES and conf >= min_conf:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    w = x2 - x1
                    h = y2 - y1

                    # Filter out implausibly small bounding boxes (false positive artifacts/noise)
                    if w < 15 or h < 15:
                        continue

                    bbox = [x1, y1, w, h]
                    class_name = CLASS_NAMES.get(cls_id, "Unknown")

                    # Check for emergency vehicle
                    is_emergency, emergency_type = self.check_emergency_vehicle(frame, int(x1), int(y1), int(x2), int(y2), class_name)
                    if is_emergency:
                        class_name = f"{emergency_type} (Emergency)"

                    detections.append((bbox, conf, cls_id, class_name, is_emergency))

        return detections

    def check_emergency_vehicle(self, frame, x1, y1, x2, y2, class_name):
        """
        Heuristic to detect Emergency Vehicles (Ambulance, Fire Truck, Police Vehicle).
        Analyzes vehicle crop for prominent red/blue/white emergency color profiles.
        """
        if class_name not in ["Car", "Truck", "Bus", "Van"]:
            return False, ""

        # Crop vehicle bounding box
        crop = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]
        if crop.size == 0 or crop.shape[0] < 30 or crop.shape[1] < 30:
            return False, ""

        # Convert to HSV for color analysis
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

        # Red color mask (Fire Truck / Ambulance markings)
        mask_red1 = cv2.inRange(hsv, np.array([0, 120, 100]), np.array([10, 255, 255]))
        mask_red2 = cv2.inRange(hsv, np.array([170, 120, 100]), np.array([180, 255, 255]))
        mask_red = mask_red1 | mask_red2

        # Blue color mask (Police / Ambulance emergency lights)
        mask_blue = cv2.inRange(hsv, np.array([100, 150, 100]), np.array([140, 255, 255]))

        # Calculate ratios
        total_pixels = crop.shape[0] * crop.shape[1]
        red_ratio = np.sum(mask_red > 0) / total_pixels
        blue_ratio = np.sum(mask_blue > 0) / total_pixels

        if red_ratio > 0.40 and class_name in ["Truck", "Bus"]:
            return True, "Fire Truck"
        elif blue_ratio > 0.20 and red_ratio > 0.05:
            return True, "Police Vehicle"
        elif red_ratio > 0.20 and class_name in ["Car", "Van", "Truck"]:
            return True, "Ambulance"

        return False, ""
