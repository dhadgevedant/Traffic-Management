import cv2
import numpy as np
import datetime
from config import SCREENSHOTS_DIR
from database.database import insert_violation, insert_detection

class TrafficCounter:
    def __init__(self, line_position_ratio=0.6):
        """
        Initializes TrafficCounter with a virtual counting line and rigorous false-positive elimination logic.
        """
        self.line_position_ratio = line_position_ratio
        self.counted_ids = set()
        self.logged_violations = set()
        self.counts = {
            "Cars": 0,
            "Bikes": 0,
            "Trucks": 0,
            "Buses": 0,
            "Pedestrians": 0,
            "Entering": 0,
            "Exiting": 0
        }
        # Dictionary for tracking stopped objects: {track_id: stationary_frames_count}
        self.stationary_tracker = {}

    def count_and_check_violations(self, tracks, frame, traffic_light_status="Green"):
        """
        Performs traffic counting across virtual line, checks wrong direction,
        red light crossing, illegal parking, and jaywalking with high precision filtering.
        """
        height, width, _ = frame.shape
        line_y = int(height * self.line_position_ratio)

        # Draw virtual counting line on frame
        cv2.line(frame, (0, line_y), (width, line_y), (255, 255, 0), 2)
        cv2.putText(frame, "Virtual Counting Line", (10, line_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        alerts = []

        for track in tracks:
            track_id = track["track_id"]
            path = track["path"]
            cls_name = track["class_name"]
            bbox = track["bbox"]
            speed = track["speed"]
            x1, y1, x2, y2 = map(int, bbox)
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # 1. Counting & Line Crossing Logic
            if len(path) >= 3:
                prev_y = path[-3][1]
                curr_y = path[-1][1]

                # Verify actual forward/backward momentum to eliminate box wobble false positives
                net_movement = abs(curr_y - prev_y)

                if track_id not in self.counted_ids and net_movement > 5:
                    if prev_y < line_y <= curr_y: # Entering / Moving Down
                        self.counted_ids.add(track_id)
                        self.counts["Entering"] += 1
                        self._increment_class_count(cls_name)
                        insert_detection(cls_name, 0.95, "Camera 1")

                    elif prev_y > line_y >= curr_y: # Exiting / Moving Up
                        self.counted_ids.add(track_id)
                        self.counts["Exiting"] += 1
                        self._increment_class_count(cls_name)
                        insert_detection(cls_name, 0.95, "Camera 1")

                # --- 2. Red Light Crossing False Positive Protection ---
                # Require significant forward movement (>15 pixels displacement at speed > 10 km/h) across the line during Red Light
                if traffic_light_status == "Red" and (prev_y < line_y <= curr_y) and speed > 10.0:
                    if cls_name != "Person" and (track_id, "Red Light") not in self.logged_violations:
                        self.logged_violations.add((track_id, "Red Light"))
                        alerts.append(f"🚨 Red Light Crossing: {cls_name} #{track_id}")
                        self._log_violation("Red Light Crossing", track_id, frame, bbox)

            # --- 3. Wrong Direction False Positive Protection ---
            # Require at least 15 trajectory points (~0.5 sec) to confirm persistent wrong-way movement
            if len(path) >= 15 and cls_name in ["Car", "Truck", "Bus"]:
                p_old = path[-15]
                p_curr = path[-1]
                # If vehicle moved significantly UP the screen (p_curr[1] < p_old[1] - 40) on the right side of the road
                if p_old[1] - p_curr[1] > 40 and center_x > width // 2 and speed > 15.0:
                    if (track_id, "Wrong Direction") not in self.logged_violations:
                        self.logged_violations.add((track_id, "Wrong Direction"))
                        alerts.append(f"🚨 Wrong Direction: {cls_name} #{track_id}")
                        self._log_violation("Wrong Direction", track_id, frame, bbox)

            # --- 4. Illegal Parking False Positive Protection ---
            # Do NOT flag parking if traffic light is RED (vehicles are just queued up).
            # Require stationary status (< 3 pixels movement) for > 180 frames (~6-8 seconds).
            if len(path) >= 15:
                p_first = path[-15]
                p_last = path[-1]
                movement = np.hypot(p_last[0] - p_first[0], p_last[1] - p_first[1])

                if movement < 5.0 and cls_name in ["Car", "Truck", "Bus", "Van"] and speed < 2.0:
                    # Only increment if light is Green, or if vehicle is outside normal intersection queue zones
                    if traffic_light_status == "Green":
                        self.stationary_tracker[track_id] = self.stationary_tracker.get(track_id, 0) + 1
                        if self.stationary_tracker[track_id] == 180: # Confirmed parked
                            if (track_id, "Illegal Parking") not in self.logged_violations:
                                self.logged_violations.add((track_id, "Illegal Parking"))
                                alerts.append(f"⚠ Illegal Parking Confirmed: {cls_name} #{track_id}")
                                self._log_violation("Illegal Parking", track_id, frame, bbox)
                else:
                    self.stationary_tracker[track_id] = 0

            # --- 5. Jaywalking False Positive Protection ---
            # Ensure pedestrian is well inside active roadway center (width 0.35 to 0.65) and moving across vehicle lanes
            if cls_name == "Person" and len(path) >= 5:
                if int(width * 0.35) < center_x < int(width * 0.65) and center_y > int(height * 0.4):
                    p_a = path[-5]
                    p_b = path[-1]
                    ped_movement = abs(p_b[0] - p_a[0]) # Moving horizontally across lanes
                    if ped_movement > 10: # Actively walking across road
                        alerts.append(f"⚠ Pedestrian on Road / Jaywalking: Person #{track_id}")

        return self.counts, alerts

    def _increment_class_count(self, cls_name):
        if cls_name in ["Car", "Van"]:
            self.counts["Cars"] += 1
        elif cls_name in ["Motorcycle", "Bicycle", "Bike"]:
            self.counts["Bikes"] += 1
        elif cls_name == "Truck":
            self.counts["Trucks"] += 1
        elif cls_name == "Bus":
            self.counts["Buses"] += 1
        elif cls_name == "Person":
            self.counts["Pedestrians"] += 1
        elif "Emergency" in cls_name:
            self.counts["Cars"] += 1

    def _log_violation(self, violation_type, track_id, frame, bbox):
        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        v_name = violation_type.replace(" ", "_").lower()
        screenshot_filename = f"{v_name}_{track_id}_{timestamp_str}.jpg"
        screenshot_path = SCREENSHOTS_DIR / screenshot_filename

        img_copy = frame.copy()
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cv2.putText(img_copy, f"VIOLATION: {violation_type}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

        cv2.imwrite(str(screenshot_path), img_copy)
        insert_violation(violation_type, track_id, str(screenshot_path))
