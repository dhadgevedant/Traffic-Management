import cv2
import numpy as np
import easyocr
import datetime
import re
from config import SCREENSHOTS_DIR
from database.database import insert_plate

class PlateReader:
    def __init__(self):
        """Initializes EasyOCR reader for Automatic Number Plate Recognition (ANPR)."""
        # Initialize EasyOCR with English language, automatically using GPU if available
        self.reader = easyocr.Reader(['en'], gpu=True, verbose=False)
        self.detected_plates = set()

    def recognize_plates(self, tracks, frame):
        """
        Processes active vehicle tracks to detect and recognize license plates.
        Returns a list of recognized plate results: [{"plate_number": str, "track_id": int, "bbox": [x1,y1,x2,y2]}]
        """
        results = []
        height, width, _ = frame.shape

        for track in tracks:
            track_id = track["track_id"]
            cls_name = track["class_name"]
            bbox = track["bbox"]
            x1, y1, x2, y2 = map(int, bbox)

            # Ensure coordinates are within frame bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)

            # We only inspect vehicles for license plates
            if cls_name in ["Car", "Truck", "Bus", "Van", "Motorcycle"] and (x2 - x1) > 50 and (y2 - y1) > 50:
                # License plates are typically in the lower third of the vehicle bounding box
                crop_y1 = y1 + int((y2 - y1) * 0.5)
                vehicle_lower_crop = frame[crop_y1:y2, x1:x2]

                if vehicle_lower_crop.size == 0:
                    continue

                # Enhance contrast for OCR
                gray = cv2.cvtColor(vehicle_lower_crop, cv2.COLOR_BGR2GRAY)
                # Apply bilateral filter to remove noise while keeping edges sharp
                filtered = cv2.bilateralFilter(gray, 11, 17, 17)

                # Perform OCR on the region
                ocr_results = self.reader.readtext(filtered, paragraph=False, detail=1)

                for (box, text, prob) in ocr_results:
                    if prob > 0.4:
                        # Clean text: remove non-alphanumeric characters and whitespace
                        clean_text = re.sub(r'[^A-Z0-9]', '', text.upper())

                        # Validate standard license plate patterns (e.g. MH12AB1234, length between 6 and 10)
                        if 5 <= len(clean_text) <= 12 and not clean_text.isdigit() and not clean_text.isalpha():
                            if clean_text not in self.detected_plates:
                                self.detected_plates.add(clean_text)
                                
                                # Save screenshot of vehicle with plate
                                timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                                screenshot_filename = f"plate_{clean_text}_{track_id}_{timestamp_str}.jpg"
                                screenshot_path = SCREENSHOTS_DIR / screenshot_filename

                                img_copy = frame.copy()
                                cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                cv2.putText(img_copy, f"ANPR: {clean_text}", (x1, y1 - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                                cv2.imwrite(str(screenshot_path), img_copy)

                                # Insert into database
                                insert_plate(clean_text, str(screenshot_path))

                            results.append({
                                "plate_number": clean_text,
                                "track_id": track_id,
                                "bbox": bbox
                            })

        return results
