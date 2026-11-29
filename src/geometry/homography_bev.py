"""
src/geometry/homography_bev.py
------------------------------
Bird's-Eye View (BEV) / Metric Radar Mapping for Robotics Navigation.

Provides:
1. 3D Metric Radar Projection: Projects obstacles onto an orthographic top-down
   radar canvas using estimated (X, Z) spatial coordinates in metres. Works for
   both ground obstacles (cones, barriers) and elevated objects (stop signs).
2. Homography Image Warping (IPM): Warps ground-plane perspective road surface
   into orthographic top-down projection via 3x3 homography matrix H.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union
import cv2
import numpy as np


class BirdEyeViewTransformer:
    """
    Bird's-Eye View (BEV) and 2D Metric Radar Transformer.

    Parameters
    ----------
    image_size : tuple of int
        (width, height) of the camera frame (e.g. (1280, 720)).
    bev_size : tuple of int
        (width, height) of the resulting top-down BEV radar canvas.
    max_range_m : float
        Maximum radar forward range in metres (default 40.0m).
    """

    def __init__(
        self,
        image_size: Tuple[int, int] = (1280, 720),
        bev_size: Tuple[int, int] = (500, 600),
        max_range_m: float = 40.0,
    ) -> None:
        self.img_w, self.img_h = image_size
        self.bev_w, self.bev_h = bev_size
        self.max_range_m = max_range_m

        # Pixels per metre scaling
        # Reserve bottom 50px for robot representation
        usable_height = self.bev_h - 60
        self.scale_px_per_m = usable_height / self.max_range_m

        # Default source trapezoid for planar road homography
        self.src_points = np.float32([
            [self.img_w * 0.40, self.img_h * 0.55],
            [self.img_w * 0.60, self.img_h * 0.55],
            [self.img_w * 0.90, self.img_h * 0.95],
            [self.img_w * 0.10, self.img_h * 0.95],
        ])
        pad_x = self.bev_w * 0.20
        self.dst_points = np.float32([
            [pad_x, 0],
            [self.bev_w - pad_x, 0],
            [self.bev_w - pad_x, self.bev_h],
            [pad_x, self.bev_h],
        ])

        self.H = cv2.getPerspectiveTransform(self.src_points, self.dst_points)

    def warp_image(self, image: np.ndarray) -> np.ndarray:
        """Warp front-facing camera frame to Bird's-Eye View."""
        return cv2.warpPerspective(
            image,
            self.H,
            (self.bev_w, self.bev_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

    def project_detections_to_bev(
        self,
        detections: List[dict],
        bev_canvas: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Projects obstacles onto the 2D Top-Down Metric Radar Map using their
        estimated (lateral_x_m, depth_z_m) physical coordinates.
        """
        if bev_canvas is None:
            canvas = np.zeros((self.bev_h, self.bev_w, 3), dtype=np.uint8)
        else:
            canvas = bev_canvas.copy()

        center_x = self.bev_w // 2
        robot_y = self.bev_h - 40

        # Draw dark grid lines
        for x_step in range(50, self.bev_w, 50):
            cv2.line(canvas, (x_step, 0), (x_step, self.bev_h), (25, 25, 25), 1)
        for y_step in range(50, self.bev_h, 50):
            cv2.line(canvas, (0, y_step), (self.bev_w, y_step), (25, 25, 25), 1)

        # Draw concentric distance rings (5m, 10m, 20m, 30m)
        ranges = [5, 10, 20, 30]
        for r_m in ranges:
            r_px = int(r_m * self.scale_px_per_m)
            if robot_y - r_px > 0:
                cv2.ellipse(canvas, (center_x, robot_y), (r_px, r_px), 0, 180, 360, (55, 55, 55), 1, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    f"{r_m}m",
                    (center_x + 8, robot_y - r_px + 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (110, 110, 110),
                    1,
                    cv2.LINE_AA,
                )

        # Draw Field of View (FOV) cone lines (~75 deg horizontal)
        fov_rad = np.radians(37.5)
        fov_len = min(robot_y, int(self.max_range_m * self.scale_px_per_m))
        fov_dx = int(fov_len * np.tan(fov_rad))
        cv2.line(canvas, (center_x, robot_y), (center_x - fov_dx, robot_y - fov_len), (40, 60, 40), 1, cv2.LINE_AA)
        cv2.line(canvas, (center_x, robot_y), (center_x + fov_dx, robot_y - fov_len), (40, 60, 40), 1, cv2.LINE_AA)

        # Draw Robot footprint (chassis & heading arrow)
        cv2.rectangle(canvas, (center_x - 14, robot_y - 12), (center_x + 14, robot_y + 16), (0, 200, 0), -1)
        # Front bumper / heading arrow
        cv2.line(canvas, (center_x, robot_y - 12), (center_x, robot_y - 24), (0, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(canvas, (center_x, robot_y - 24), 3, (0, 255, 0), -1)
        cv2.putText(canvas, "ROBOT", (center_x - 22, robot_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1)

        # Plot each detection onto the radar
        for det in detections:
            x_m = det.get("lateral_x_m", 0.0)
            z_m = det.get("depth_z_m", 5.0)

            # Map (x_m, z_m) to radar pixel coordinates (px, py)
            px = int(center_x + (x_m * self.scale_px_per_m))
            py = int(robot_y - (z_m * self.scale_px_per_m))

            # Clamp or check bounds
            if 0 <= py < self.bev_h and 0 <= px < self.bev_w:
                cls_name = det.get("class_name", "")
                if "Cone" in cls_name:
                    color = (0, 140, 255)  # Orange
                elif "Barricade" in cls_name:
                    color = (0, 215, 255)  # Amber
                else:
                    color = (30, 30, 240)  # Red (Sign)

                # Obstacle marker & halo
                cv2.circle(canvas, (px, py), 7, color, -1, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 11, (255, 255, 255), 1, cv2.LINE_AA)

                # Label text
                label = det.get("annotation_text", "")
                cv2.putText(
                    canvas,
                    label,
                    (max(5, min(self.bev_w - 110, px + 12)), max(15, min(self.bev_h - 10, py + 4))),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        return canvas
