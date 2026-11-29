"""
src/geometry/homography_bev.py
------------------------------
Bird's-Eye View (BEV) / Inverse Perspective Mapping (IPM) for Robotics Navigation.

Warps front-facing perspective camera frames into a top-down orthographic
road plane for robotic path planning and obstacle occupancy mapping.

Math:
    [x_bev, y_bev, 1]^T ~ H * [u, v, 1]^T
where H in R^{3x3} is computed from 4 coplanar ground control points via DLT.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union
import cv2
import numpy as np


class BirdEyeViewTransformer:
    """
    Inverse Perspective Mapping (IPM) transformer.

    Parameters
    ----------
    image_size : tuple of int
        (width, height) of the input perspective image (e.g. (1280, 720)).
    bev_size : tuple of int
        (width, height) of the resulting top-down BEV image (e.g. (600, 800)).
    src_points : np.ndarray, optional
        4 source trapezoidal points in camera perspective [top-left, top-right, bottom-right, bottom-left].
    dst_points : np.ndarray, optional
        4 destination rectangle points in orthographic top-down coordinates.
    """

    def __init__(
        self,
        image_size: Tuple[int, int] = (1280, 720),
        bev_size: Tuple[int, int] = (600, 800),
        src_points: Optional[np.ndarray] = None,
        dst_points: Optional[np.ndarray] = None,
    ) -> None:
        self.img_w, self.img_h = image_size
        self.bev_w, self.bev_h = bev_size

        # Default source trapezoid for a standard forward-facing autonomous driving camera
        if src_points is None:
            self.src_points = np.float32([
                [self.img_w * 0.40, self.img_h * 0.55],  # Top-left (horizon)
                [self.img_w * 0.60, self.img_h * 0.55],  # Top-right
                [self.img_w * 0.90, self.img_h * 0.95],  # Bottom-right (near robot)
                [self.img_w * 0.10, self.img_h * 0.95],  # Bottom-left
            ])
        else:
            self.src_points = np.float32(src_points)

        # Default destination top-down bird's-eye view rectangle
        if dst_points is None:
            pad_x = self.bev_w * 0.20
            self.dst_points = np.float32([
                [pad_x, 0],                            # Top-left (far)
                [self.bev_w - pad_x, 0],               # Top-right
                [self.bev_w - pad_x, self.bev_h],      # Bottom-right (robot base)
                [pad_x, self.bev_h],                   # Bottom-left
            ])
        else:
            self.dst_points = np.float32(dst_points)

        # Compute 3x3 Homography Matrix and its inverse
        self.H = cv2.getPerspectiveTransform(self.src_points, self.dst_points)
        self.H_inv = cv2.getPerspectiveTransform(self.dst_points, self.src_points)

    def warp_image(self, image: np.ndarray) -> np.ndarray:
        """
        Warp a perspective image into Bird's-Eye View.

        Parameters
        ----------
        image : np.ndarray
            Input BGR image (H x W x 3).

        Returns
        -------
        np.ndarray
            Top-down orthographic BEV image (bev_h x bev_w x 3).
        """
        return cv2.warpPerspective(
            image,
            self.H,
            (self.bev_w, self.bev_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

    def transform_points(self, points: Union[np.ndarray, list]) -> np.ndarray:
        """
        Transform 2D points from perspective coordinates to BEV coordinates.

        Parameters
        ----------
        points : array-like of shape (N, 2)
            List or array of (u, v) points in the original image.

        Returns
        -------
        np.ndarray
            Transformed points of shape (N, 2) in BEV coordinates.
        """
        pts = np.float32(points).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, self.H)
        return transformed.reshape(-1, 2)

    def project_detections_to_bev(
        self,
        detections: List[dict],
        bev_canvas: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Draws obstacle contact locations and distance concentric rings onto
        a 2D bird's-eye view radar map.
        """
        if bev_canvas is None:
            canvas = np.zeros((self.bev_h, self.bev_w, 3), dtype=np.uint8)
        else:
            canvas = bev_canvas.copy()

        # Draw distance range rings (e.g. 5m, 10m, 20m equivalents)
        center_x = self.bev_w // 2
        robot_y = self.bev_h - 20
        # Robot position indicator
        cv2.circle(canvas, (center_x, robot_y), 8, (0, 255, 0), -1)
        cv2.putText(canvas, "ROBOT", (center_x - 24, robot_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        # Concentric distance circles
        for r_m, r_px in [(5, 180), (10, 360), (15, 540)]:
            cv2.ellipse(canvas, (center_x, robot_y), (r_px, r_px), 0, 180, 360, (50, 50, 50), 1)
            cv2.putText(canvas, f"{r_m}m", (center_x + 8, robot_y - r_px + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)

        # Plot each detection's ground contact point (bottom-center of bounding box)
        for det in detections:
            x1, y1, x2, y2 = det["bbox_xyxy"]
            bottom_center = [(x1 + x2) / 2.0, y2]
            bev_pt = self.transform_points([bottom_center])[0]
            bx, by = int(bev_pt[0]), int(bev_pt[1])

            if 0 <= bx < self.bev_w and 0 <= by < self.bev_h:
                color = (0, 140, 255) if "Cone" in det.get("class_name", "") else (0, 0, 255)
                cv2.circle(canvas, (bx, by), 6, color, -1)
                cv2.putText(
                    canvas,
                    det.get("annotation_text", ""),
                    (bx + 8, by - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        return canvas
