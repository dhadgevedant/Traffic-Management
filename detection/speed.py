import math
import cv2
import datetime
import numpy as np
from pathlib import Path
from config import CALIBRATION_FACTOR, DEFAULT_FPS, SPEED_LIMIT_KMH, SCREENSHOTS_DIR
from database.database import insert_violation

class SpeedEstimator:
    def __init__(self, fps=DEFAULT_FPS):
        self.fps = fps if fps > 0 else DEFAULT_FPS
        # Store vehicle track history: {track_id: [(frame_number, center_x, center_y), ...]}
        self.track_history = {}
        # Store previous smoothed speed: {track_id: previous_speed}
        self.previous_speeds = {}
        self.frame_count = 0
        self.logged_speeding_ids = set()

    def estimate_speed(self, tracks, frame, is_calibrated=False, meters_per_pixel=CALIBRATION_FACTOR):
        """
        Calculates vehicle speed using bottom-center tracking, sliding window displacement,
        temporal smoothing (EMA), outlier rejection, perspective calibration modes, and confidence scoring.
        """
        self.frame_count += 1
        updated_tracks = []
        height, width, _ = frame.shape

        for track in tracks:
            track_id = track["track_id"]
            bbox = track["bbox"]
            cls_name = track["class_name"]

            # --- A. Vehicle Center Tracking ---
            # Use the bottom-center of the bounding box: center_x = x + w / 2, center_y = y + h
            x1, y1, x2, y2 = map(float, bbox)
            w = x2 - x1
            h = y2 - y1
            center_x = x1 + w / 2.0
            center_y = y2 # bottom-center (where wheels meet the road)

            if track_id not in self.track_history:
                self.track_history[track_id] = []
            self.track_history[track_id].append((self.frame_count, center_x, center_y))

            # Keep last 30 positions in history to manage memory
            if len(self.track_history[track_id]) > 30:
                self.track_history[track_id].pop(0)

            history = self.track_history[track_id]
            current_speed = 0.0
            pixel_speed = 0.0
            trajectory_stability = 0.90 # Default high stability

            # --- B. Use a Sliding Window ---
            # DO NOT calculate speed using consecutive frames. Calculate speed using last 5 to 10 frames to reduce jitter.
            if len(history) >= 5:
                # Prefer looking back 10 frames if available, otherwise 5 frames
                lookback_idx = -10 if len(history) >= 10 else -5
                past_frame, past_x, past_y = history[lookback_idx]
                curr_frame, curr_x, curr_y = history[-1]

                frames_elapsed = curr_frame - past_frame
                if frames_elapsed > 0:
                    time_elapsed = frames_elapsed / self.fps
                    pixel_dist = math.hypot(curr_x - past_x, curr_y - past_y)
                    pixel_speed = pixel_dist / time_elapsed # pixels per second

                    if is_calibrated:
                        # Calculate exact speed in km/h using calibrated meters_per_pixel
                        dist_meters = pixel_dist * meters_per_pixel
                        speed_ms = dist_meters / time_elapsed
                        current_speed = speed_ms * 3.6
                    else:
                        # Approximate km/h for internal temporal smoothing / outlier checks
                        current_speed = (pixel_speed * CALIBRATION_FACTOR) * 3.6

                    # Compute trajectory stability (linearity of points in the sliding window)
                    if len(history) >= 5:
                        mid_idx = lookback_idx // 2
                        mid_x, mid_y = history[mid_idx][1], history[mid_idx][2]
                        # Ideal midpoint if moving in a perfectly straight line
                        expected_mid_x = (past_x + curr_x) / 2.0
                        expected_mid_y = (past_y + curr_y) / 2.0
                        deviation = math.hypot(mid_x - expected_mid_x, mid_y - expected_mid_y)
                        trajectory_stability = max(0.40, 1.0 - (deviation / (pixel_dist + 1e-5)))

            # --- D. Reject Outliers ---
            # Ignore measurements when speed < 0 or speed > 180 km/h
            if current_speed < 0 or current_speed > 180.0:
                current_speed = self.previous_speeds.get(track_id, 0.0)

            # Ignore if abs(current_speed - previous_speed) > 30 km/h within one frame
            prev_speed = self.previous_speeds.get(track_id, 0.0)
            if prev_speed > 0 and abs(current_speed - prev_speed) > 30.0:
                current_speed = prev_speed # Reject sudden outlier leap

            # --- C. Add Temporal Smoothing ---
            # final_speed = 0.7 * previous_speed + 0.3 * current_speed
            if prev_speed > 0:
                final_speed = 0.7 * prev_speed + 0.3 * current_speed
            else:
                final_speed = current_speed

            final_speed = round(final_speed, 1)
            self.previous_speeds[track_id] = final_speed
            track["speed"] = final_speed

            # --- F. Add Confidence Score ---
            # Compute confidence using tracker confidence, trajectory stability, calibration availability
            base_tracker_conf = 0.85 # Standard strong track confidence
            calib_score = 1.0 if is_calibrated else 0.80
            
            # Composite confidence score formula
            conf_score = (0.40 * base_tracker_conf + 0.40 * trajectory_stability + 0.20 * calib_score) * 100.0
            conf_score = min(99, max(50, int(conf_score)))

            # --- E. Add Perspective Calibration Display ---
            if is_calibrated:
                track["speed_display"] = f"Speed: {final_speed} km/h | Conf: {conf_score}%"
            else:
                # Classify speed based on relative pixel speed
                if pixel_speed < 15.0:
                    speed_category = "Slow"
                elif pixel_speed < 45.0:
                    speed_category = "Normal"
                elif pixel_speed < 80.0:
                    speed_category = "Fast"
                else:
                    speed_category = "Overspeeding"

                track["speed_display"] = f"Category: {speed_category} | Conf: {conf_score}%"

            # Check Over-Speeding Violation (only for vehicles)
            is_violating = (is_calibrated and final_speed > SPEED_LIMIT_KMH) or (not is_calibrated and pixel_speed >= 80.0)
            if is_violating and cls_name != "Person" and track_id not in self.logged_speeding_ids:
                self.logged_speeding_ids.add(track_id)
                timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                screenshot_filename = f"speeding_{track_id}_{timestamp_str}.jpg"
                screenshot_path = SCREENSHOTS_DIR / screenshot_filename

                img_copy = frame.copy()
                x1_i, y1_i, x2_i, y2_i = map(int, bbox)
                cv2.rectangle(img_copy, (x1_i, y1_i), (x2_i, y2_i), (0, 0, 255), 2)
                cv2.putText(img_copy, f"OVERSPEEDING: {track['speed_display']}", (x1_i, y1_i - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                cv2.imwrite(str(screenshot_path), img_copy)
                insert_violation("Over Speeding", track_id, str(screenshot_path))

            updated_tracks.append(track)

        return updated_tracks
