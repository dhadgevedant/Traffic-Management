import datetime
import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort
from database.database import insert_or_update_tracking

class TrafficTracker:
    def __init__(self, max_age=30, n_init=3):
        """Initializes the DeepSORT tracker."""
        self.tracker = DeepSort(max_age=max_age, n_init=n_init, embedder="mobilenet", half=False)
        # Dictionary to store trajectory history and timing: {track_id: {"entry_time": str, "class_name": str, "path": [(x,y), ...], "speed": float, "is_emergency": bool}}
        self.track_history = {}

    def update(self, detections, frame):
        """
        Updates the tracker with YOLOv8 detections.
        detections format: [([x, y, w, h], confidence, class_id, class_name, is_emergency)]
        """
        # DeepSORT expects raw_detections format: [([x, y, w, h], confidence, class_id)]
        raw_detections = []
        meta_map = {} # Map bounding box / class_id to extra metadata (class_name, is_emergency)

        for bbox, conf, cls_id, cls_name, is_emerg in detections:
            raw_detections.append((bbox, conf, cls_id))
            # Create a simple hashable key based on box coordinates to retrieve metadata
            key = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]), cls_id)
            meta_map[key] = (cls_name, is_emerg)

        tracks = self.tracker.update_tracks(raw_detections, frame=frame)
        active_tracks = []

        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = int(track.track_id)
            ltrb = track.to_ltrb() # [x1, y1, x2, y2]
            cls_id = track.det_class

            # Calculate center point for trajectory path
            center_x = int((ltrb[0] + ltrb[2]) / 2)
            center_y = int((ltrb[1] + ltrb[3]) / 2)

            # Retrieve class name and emergency status if available from recent detection
            cls_name = "Object"
            is_emerg = False
            if track.det_conf:
                # Find matching metadata
                for (bx1, by1, bw, bh, bcls), (c_name, c_emerg) in meta_map.items():
                    if bcls == cls_id:
                        cls_name = c_name
                        is_emerg = c_emerg
                        break

            if track_id not in self.track_history:
                self.track_history[track_id] = {
                    "entry_time": now_str,
                    "class_name": cls_name,
                    "path": [(center_x, center_y)],
                    "speed": 0.0,
                    "is_emergency": is_emerg
                }
                # Initial insert into tracking table
                insert_or_update_tracking(track_id, now_str, now_str, 0.0)
            else:
                self.track_history[track_id]["path"].append((center_x, center_y))
                # Keep path length manageable
                if len(self.track_history[track_id]["path"]) > 60:
                    self.track_history[track_id]["path"].pop(0)

                # Update exit time in database periodically
                insert_or_update_tracking(track_id, self.track_history[track_id]["entry_time"], now_str, self.track_history[track_id]["speed"])

            # Use persisted class_name if not newly detected in this frame
            hist = self.track_history[track_id]
            active_tracks.append({
                "track_id": track_id,
                "bbox": ltrb,
                "class_name": hist["class_name"],
                "path": hist["path"],
                "speed": hist["speed"],
                "entry_time": hist["entry_time"],
                "is_emergency": hist["is_emergency"]
            })

        return active_tracks
