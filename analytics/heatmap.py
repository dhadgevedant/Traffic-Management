import cv2
import numpy as np

class TrafficHeatmap:
    def __init__(self, width=1280, height=720):
        """Initializes a cumulative accumulation buffer for generating traffic heatmaps."""
        self.width = width
        self.height = height
        # Accumulator array initialized to zeros
        self.heatmap_accum = np.zeros((height, width), dtype=np.float32)

    def update(self, tracks, frame_shape):
        """
        Updates the heatmap accumulator with current track bounding box centers/paths.
        """
        h, w = frame_shape[:2]
        if h != self.height or w != self.width:
            self.height = h
            self.width = w
            self.heatmap_accum = np.zeros((height, width), dtype=np.float32)

        for track in tracks:
            bbox = track["bbox"]
            x1, y1, x2, y2 = map(int, bbox)
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # Add a Gaussian blotch at the center of each vehicle
            if 0 <= center_x < self.width and 0 <= center_y < self.height:
                # Add intensity to the region
                radius = 30
                y_min, y_max = max(0, center_y - radius), min(self.height, center_y + radius)
                x_min, x_max = max(0, center_x - radius), min(self.width, center_x + radius)
                
                for y in range(y_min, y_max):
                    for x in range(x_min, x_max):
                        dist = np.hypot(x - center_x, y - center_y)
                        if dist < radius:
                            self.heatmap_accum[y, x] += (1.0 - dist / radius) * 0.5

    def get_heatmap_overlay(self, frame):
        """
        Generates a visually stunning color-mapped heatmap overlaid onto the input frame.
        """
        # Normalize accumulator to 0-255
        max_val = np.max(self.heatmap_accum)
        if max_val > 0:
            norm_accum = np.uint8(255 * (self.heatmap_accum / max_val))
        else:
            norm_accum = np.uint8(self.heatmap_accum)

        # Apply colormap (e.g. JET or HOT)
        color_heatmap = cv2.applyColorMap(norm_accum, cv2.COLORMAP_JET)

        # Remove background (zero accumulation areas) by creating a mask
        mask = norm_accum > 10
        
        # Alpha blend with original frame
        overlay = frame.copy()
        alpha = 0.6
        overlay[mask] = cv2.addWeighted(color_heatmap, alpha, frame, 1 - alpha, 0)[mask]

        return overlay
