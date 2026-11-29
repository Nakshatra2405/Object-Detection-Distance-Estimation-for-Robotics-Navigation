"""
src/utils/visualization.py
--------------------------
Visualization utilities for annotating detected objects, distances,
and rendering heads-up displays (HUD) for robotics navigation.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union
import cv2
import numpy as np


# Palette for classes (BGR)
CLASS_COLORS = {
    "Cones": (0, 140, 255),               # Vibrant Safety Orange
    "traffic Sign boards": (30, 30, 220), # Deep Crimson / Red
    "Barricades": (0, 215, 255),          # Amber / Yellow
}
DEFAULT_COLOR = (0, 255, 0)               # Bright Green


def draw_detections(
    image: np.ndarray,
    detections: list,
    line_thickness: int = 2,
    font_scale: float = 0.6,
    show_coordinates: bool = True,
) -> np.ndarray:
    """
    Draws bounding boxes and formatted distance annotations onto an image.

    Annotations follow the exact assignment requirement:
        e.g. "Cone, 1.5m", "Stop Sign, 3.2m", "Barricade, 2.1m"

    Parameters
    ----------
    image : np.ndarray
        Input BGR image (H x W x 3).
    detections : list of dict
        Each dict must contain:
            - 'bbox_xyxy': [x1, y1, x2, y2]
            - 'class_name': str
            - 'confidence': float
            - 'annotation_text': str (e.g. "Cone, 1.5m")
            - 'distance_m': float (optional)
            - 'depth_z_m': float (optional)
            - 'lateral_x_m': float (optional)
    line_thickness : int
        Thickness of bounding box boundaries.
    font_scale : float
        Scale for text labels.
    show_coordinates : bool
        Whether to show lateral/longitudinal coordinates in sub-text.

    Returns
    -------
    np.ndarray
        Annotated BGR image.
    """
    out = image.copy()

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox_xyxy"]]
        cls_name = det.get("class_name", "object")
        color = CLASS_COLORS.get(cls_name, DEFAULT_COLOR)

        # 1. Draw crisp bounding box
        cv2.rectangle(out, (x1, y1), (x2, y2), color, line_thickness, cv2.LINE_AA)

        # Draw decorative corner accents
        corner_len = min(15, (x2 - x1) // 4, (y2 - y1) // 4)
        if corner_len > 0:
            # Top-left
            cv2.line(out, (x1, y1), (x1 + corner_len, y1), (255, 255, 255), line_thickness + 1, cv2.LINE_AA)
            cv2.line(out, (x1, y1), (x1, y1 + corner_len), (255, 255, 255), line_thickness + 1, cv2.LINE_AA)
            # Bottom-right
            cv2.line(out, (x2, y2), (x2 - corner_len, y2), (255, 255, 255), line_thickness + 1, cv2.LINE_AA)
            cv2.line(out, (x2, y2), (x2, y2 - corner_len), (255, 255, 255), line_thickness + 1, cv2.LINE_AA)

        # 2. Main annotation string: "Cone, 1.5m"
        text = det.get("annotation_text", f"{cls_name}")
        conf = det.get("confidence", None)
        if conf is not None:
            text_full = f"{text} ({conf:.2f})"
        else:
            text_full = text

        (text_w, text_h), baseline = cv2.getTextSize(
            text_full, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2
        )

        # Background badge for text
        badge_y1 = max(0, y1 - text_h - baseline - 8)
        badge_y2 = y1
        badge_x1 = x1
        badge_x2 = min(out.shape[1], x1 + text_w + 12)

        cv2.rectangle(out, (badge_x1, badge_y1), (badge_x2, badge_y2), color, -1)
        # White text inside colored badge
        cv2.putText(
            out,
            text_full,
            (badge_x1 + 6, badge_y2 - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Optional bottom badge with (X, Z) coordinates in metres
        if show_coordinates and "lateral_x_m" in det and "depth_z_m" in det:
            sub_text = f"X:{det['lateral_x_m']:+.1f}m | Z:{det['depth_z_m']:.1f}m"
            cv2.putText(
                out,
                sub_text,
                (x1 + 4, min(out.shape[0] - 5, y2 + 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    return out
