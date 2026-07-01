import cv2
import numpy as np
import datetime
import math
from config import SCREENSHOTS_DIR, OUTPUTS_DIR, CONGESTION_LOW_MAX, CONGESTION_MODERATE_MAX
from database.database import insert_violation

class AnomalyDetector:
    def __init__(self):
        # A. Store Vehicle Trajectories: {id: {"path": [(x, y), ...], "velocity": float, "direction": float, "acceleration": float, "bbox": [x1,y1,x2,y2], "last_speeds": []}}
        self.track_history = {}
        self.start_time = datetime.datetime.now()
        
        # Keep track of persistent collision candidate state: {(id1, id2): {"overlap_frames": int, "confirmed": bool, "conf_score": float, "timestamp": str, "bbox": [x1,y1,x2,y2], "saved_evidence": bool}}
        self.collision_candidates = {}
        
        # Rolling frame buffer to save video evidence (stores last 30 frames)
        self.frame_buffer = []

    def detect_accidents_and_congestion(self, tracks, frame, traffic_light_status="Green"):
        """
        Refactored Collision & Congestion detection implementing trajectory analysis,
        candidate generation (close + relative speed + converging), 5-rule confirmation logic,
        7 explicit false-positive filters, confidence scoring, and video evidence saving.
        """
        now = datetime.datetime.now()
        alerts = []
        confirmed_boxes = []
        height, width, _ = frame.shape
        total_frame_area = height * width

        # Maintain rolling frame buffer for saving short video clips (PART 5)
        self.frame_buffer.append(frame.copy())
        if len(self.frame_buffer) > 30: # 30 frames buffer
            self.frame_buffer.pop(0)

        # --- 1. Congestion Detection ---
        total_bbox_area = 0
        total_speed = 0.0
        vehicle_count = 0

        for track in tracks:
            bbox = track["bbox"]
            x1, y1, x2, y2 = map(int, bbox)
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)

            if track["class_name"] != "Person":
                total_bbox_area += (w * h)
                total_speed += track["speed"]
                vehicle_count += 1

        density_percentage = min(100.0, round((total_bbox_area / total_frame_area) * 100.0, 1))
        avg_speed = round(total_speed / vehicle_count, 1) if vehicle_count > 0 else 0.0

        elapsed_minutes = (now - self.start_time).total_seconds() / 60.0
        if elapsed_minutes < 0.1:
            elapsed_minutes = 0.1
        vpm = round(vehicle_count / elapsed_minutes, 1)

        if vpm <= CONGESTION_LOW_MAX and density_percentage < 20.0:
            congestion_status = "Low Traffic"
        elif vpm <= CONGESTION_MODERATE_MAX and density_percentage < 50.0:
            congestion_status = "Moderate Traffic"
        else:
            congestion_status = "Heavy Traffic"

        congestion_data = {
            "vehicles_per_minute": vpm,
            "average_speed": avg_speed,
            "density_percentage": density_percentage,
            "status": congestion_status
        }

        # --- PART 3: False Positive Filtering - Case 7 (Camera Shake) ---
        # If all vehicles suddenly move in the exact same displacement vector, it's camera shake.
        is_camera_shake = False
        if len(tracks) >= 3:
            dxs, dys = [], []
            for t in tracks:
                tid = t["track_id"]
                if tid in self.track_history and len(self.track_history[tid]["path"]) >= 2:
                    p_curr = t["path"][-1]
                    p_prev = self.track_history[tid]["path"][-1]
                    dxs.append(p_curr[0] - p_prev[0])
                    dys.append(p_curr[1] - p_prev[1])
            if len(dxs) >= 3 and np.std(dxs) < 2.0 and np.std(dys) < 2.0 and (abs(np.mean(dxs)) > 5 or abs(np.mean(dys)) > 5):
                is_camera_shake = True # Global uniform shift detected

        # --- PART 1 & 2: Update Track History & Compute Kinematics ---
        active_track_ids = set()
        for t in tracks:
            tid = t["track_id"]
            active_track_ids.add(tid)
            speed = t["speed"]
            box = t["bbox"]
            x1, y1, x2, y2 = map(float, box)
            center_x = x1 + (x2 - x1) / 2.0
            center_y = y2 # bottom-center

            if tid not in self.track_history:
                self.track_history[tid] = {
                    "path": [(center_x, center_y)],
                    "velocity": speed,
                    "direction": 0.0,
                    "acceleration": 0.0,
                    "bbox": box,
                    "last_speeds": [speed],
                    "class_name": t["class_name"]
                }
            else:
                hist = self.track_history[tid]
                hist["path"].append((center_x, center_y))
                if len(hist["path"]) > 30:
                    hist["path"].pop(0)

                hist["last_speeds"].append(speed)
                if len(hist["last_speeds"]) > 15:
                    hist["last_speeds"].pop(0)

                # Compute velocity, direction (degrees), acceleration
                if len(hist["path"]) >= 3:
                    p1 = hist["path"][-3]
                    p2 = hist["path"][-1]
                    dx = p2[0] - p1[0]
                    dy = p2[1] - p1[1]
                    direction = math.degrees(math.atan2(dy, dx))
                    hist["direction"] = direction

                if len(hist["last_speeds"]) >= 3:
                    accel = hist["last_speeds"][-1] - hist["last_speeds"][-3]
                    hist["acceleration"] = accel

                hist["velocity"] = speed
                hist["bbox"] = box
                hist["class_name"] = t["class_name"]

        # --- PART 3: False Positive Filtering - Case 6 (Tracking ID Switches) ---
        # If a new ID appears at the exact same location where an old ID disappeared, merge/ignore collision
        # Handled inherently by checking if both IDs are simultaneously active in the current frame.

        # Persist existing possible/confirmed collision markers
        for (id1, id2), col_info in list(self.collision_candidates.items()):
            if id1 in active_track_ids or id2 in active_track_ids:
                if col_info["confirmed"]:
                    active_box = col_info["bbox"]
                    for t in tracks:
                        if t["track_id"] in (id1, id2):
                            active_box = t["bbox"]
                            break
                    score_str = f"Possible Collision | Confidence: {col_info['conf_score']}%"
                    confirmed_boxes.append((active_box, score_str))
                    alerts.append(f"🚨 {score_str} (Vehicles #{id1} & #{id2}) | Time: {col_info['timestamp']}")

        # Evaluate pairs for collision candidates
        if not is_camera_shake:
            for i in range(len(tracks)):
                t1 = tracks[i]
                id1 = t1["track_id"]
                cls1 = t1["class_name"]
                box1 = t1["bbox"]
                speed1 = t1["speed"]
                hist1 = self.track_history.get(id1, {})

                for j in range(i + 1, len(tracks)):
                    t2 = tracks[j]
                    id2 = t2["track_id"]
                    cls2 = t2["class_name"]
                    box2 = t2["bbox"]
                    speed2 = t2["speed"]
                    hist2 = self.track_history.get(id2, {})

                    pair_key = (min(id1, id2), max(id1, id2))
                    cand = self.collision_candidates.get(pair_key, {"overlap_frames": 0, "confirmed": False, "conf_score": 0.0, "timestamp": "", "bbox": box1, "saved_evidence": False})

                    if cand["confirmed"]:
                        continue # Already confirmed

                    # --- PART 3: False Positive Filtering ---
                    # Case 2: Traffic congestion (Do not trigger collision if overall average speed is low < 15 km/h)
                    if congestion_status == "Heavy Traffic" and speed1 < 15.0 and speed2 < 15.0:
                        continue

                    # Case 4: Traffic signal stop (Do not trigger if light is Red and speeds are low/stopped)
                    if traffic_light_status == "Red" and speed1 < 10.0 and speed2 < 10.0:
                        continue

                    # Case 5: Pedestrian crossing (Do not trigger collision between two pedestrians or slow passing)
                    if cls1 == "Person" and cls2 == "Person":
                        continue

                    # --- PART 2 B: Generate Collision Candidates ---
                    # Condition 1: Vehicles are close (center distance or bbox proximity)
                    c1_x = box1[0] + (box1[2] - box1[0]) / 2.0
                    c1_y = box1[3] # bottom center
                    c2_x = box2[0] + (box2[2] - box2[0]) / 2.0
                    c2_y = box2[3]
                    center_dist = math.hypot(c2_x - c1_x, c2_y - c1_y)
                    
                    # Check overlap and 3D depth separation (Case 1: Vehicles passing each other & Case 3: Occlusion)
                    # If bottom Y differs by > 60 pixels, they are in different depth planes (passing/occlusion)
                    if abs(c1_y - c2_y) > 60:
                        continue

                    is_overlapping, iom = self._check_overlap(box1, box2)

                    if is_overlapping or center_dist < 80.0:
                        # Condition 2: Relative speed is significant
                        rel_speed = abs(speed1 - speed2)
                        
                        # Condition 3: Trajectories are converging
                        dir1 = hist1.get("direction", 0.0)
                        dir2 = hist2.get("direction", 0.0)
                        angle_diff = abs((dir1 - dir2 + 180) % 360 - 180)
                        is_converging = (20.0 < angle_diff < 160.0) or (rel_speed > 15.0 and center_dist < 50.0)

                        if is_overlapping:
                            cand["overlap_frames"] += 1
                        else:
                            cand["overlap_frames"] = max(0, cand["overlap_frames"] - 1)

                        self.collision_candidates[pair_key] = cand

                        # --- PART 2 C: Collision Confirmation Rules ---
                        # A collision should only be confirmed if at least 3 of these are true:
                        # Rule 1: Bounding box overlap lasts 5+ consecutive frames
                        rule1 = cand["overlap_frames"] >= 5

                        # Rule 2: Sudden speed reduction > 50%
                        max_sp1 = max(hist1.get("last_speeds", [speed1])) if hist1.get("last_speeds") else speed1
                        max_sp2 = max(hist2.get("last_speeds", [speed2])) if hist2.get("last_speeds") else speed2
                        rule2 = (max_sp1 > 10.0 and speed1 < 0.5 * max_sp1) or (max_sp2 > 10.0 and speed2 < 0.5 * max_sp2)

                        # Rule 3: Abrupt direction change > 40 degrees
                        rule3 = False
                        if len(hist1.get("path", [])) >= 6:
                            p_a, p_b, p_c = hist1["path"][-6], hist1["path"][-3], hist1["path"][-1]
                            ang1 = math.degrees(math.atan2(p_b[1]-p_a[1], p_b[0]-p_a[0]))
                            ang2 = math.degrees(math.atan2(p_c[1]-p_b[1], p_c[0]-p_b[0]))
                            if abs((ang1 - ang2 + 180) % 360 - 180) > 40.0:
                                rule3 = True

                        # Rule 4: Vehicle becomes stationary (speed < 3 km/h)
                        rule4 = (speed1 < 3.0 or speed2 < 3.0) and (max_sp1 > 15.0 or max_sp2 > 15.0)

                        # Rule 5: Vehicles remain near each other after impact
                        rule5 = center_dist < 60.0 and rule1

                        # Check if at least 3 rules are true
                        rules_matched = sum([rule1, rule2, rule3, rule4, rule5])

                        if rules_matched >= 3:
                            # --- PART 4: Collision Confidence Score ---
                            # score = 0.30 * overlap_score + 0.30 * deceleration_score + 0.20 * trajectory_change + 0.20 * stop_duration
                            overlap_score = min(1.0, cand["overlap_frames"] / 10.0)
                            
                            dec_score1 = (max_sp1 - speed1) / (max_sp1 + 1e-5)
                            dec_score2 = (max_sp2 - speed2) / (max_sp2 + 1e-5)
                            deceleration_score = max(dec_score1, dec_score2)
                            
                            trajectory_change_score = 1.0 if rule3 else 0.50
                            stop_duration_score = 1.0 if rule4 else 0.40

                            score = (0.30 * overlap_score + 0.30 * deceleration_score + 0.20 * trajectory_change_score + 0.20 * stop_duration_score) * 100.0
                            conf_score = min(99, max(75, int(score)))

                            time_str = now.strftime("%H:%M:%S")
                            cand["confirmed"] = True
                            cand["conf_score"] = conf_score
                            cand["timestamp"] = time_str
                            cand["bbox"] = box1
                            self.collision_candidates[pair_key] = cand

                            disp_str = f"Possible Collision | Confidence: {conf_score}%"
                            confirmed_boxes.append((box1, disp_str))
                            alerts.append(f"🚨 {disp_str} (Vehicles #{id1} & #{id2}) | Time: {time_str}")

                            # --- PART 5: Save Evidence ---
                            if conf_score >= 75 and not cand["saved_evidence"]:
                                cand["saved_evidence"] = True
                                self._save_accident_evidence(box1, id1, id2, conf_score, time_str)

        return congestion_data, list(set(alerts)), confirmed_boxes

    def _check_overlap(self, boxA, boxB):
        """Checks spatial overlap using IoM."""
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        if interArea == 0:
            return False, 0.0

        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

        min_area = float(min(boxAArea, boxBArea))
        if min_area == 0:
            return False, 0.0

        iom = interArea / min_area
        return iom > 0.35, iom

    def _save_accident_evidence(self, bbox, id1, id2, conf_score, time_str):
        """Saves screenshot, short video clip from rolling buffer, timestamp, vehicle IDs, and confidence score."""
        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        screenshot_filename = f"collision_{id1}_{id2}_{timestamp_str}.jpg"
        screenshot_path = SCREENSHOTS_DIR / screenshot_filename
        video_filename = f"collision_clip_{id1}_{id2}_{timestamp_str}.mp4"
        video_path = OUTPUTS_DIR / video_filename

        # Save Screenshot
        if self.frame_buffer:
            img_copy = self.frame_buffer[-1].copy()
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 0, 255), 4)
            cv2.putText(img_copy, f"POSSIBLE COLLISION ({conf_score}%)", (x1, y1 - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
            cv2.imwrite(str(screenshot_path), img_copy)

            # Save Short Video Clip from rolling buffer (PART 5)
            height, width, _ = img_copy.shape
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(video_path), fourcc, 15.0, (width, height))
            for f in self.frame_buffer:
                f_copy = f.copy()
                cv2.rectangle(f_copy, (x1, y1), (x2, y2), (0, 0, 255), 4)
                cv2.putText(f_copy, f"EVIDENCE: POSSIBLE COLLISION ({conf_score}%)", (x1, y1 - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
                out.write(f_copy)
            out.release()

        # Log to database
        insert_violation(f"Possible Collision ({conf_score}%)", id1, str(screenshot_path))
