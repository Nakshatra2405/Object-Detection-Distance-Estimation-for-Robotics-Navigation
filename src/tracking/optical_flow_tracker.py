"""
src/tracking/optical_flow_tracker.py
------------------------------------
Lucas-Kanade Sparse Optical Flow for Robotic Obstacle Motion Tracking.

Tracks feature points within detected obstacle bounding boxes across consecutive
frames to determine relative 2D obstacle velocity vectors and looming behavior.

Math:
    Brightness Constancy: I(x, y, t) = I(x + dx, y + dy, t + dt)
    Optical Flow Equation: I_x * u + I_y * v + I_t = 0
    Solved in a local window W via Least Squares:
        [u, v]^T = (A^T A)^{-1} A^T b
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class TrackedObstacle:
    """Obstacle with motion velocity tracking."""
    track_id: int
    class_name: str
    bbox_xyxy: List[float]
    velocity_xy: Tuple[float, float]  # (vx, vy) in pixels/frame
    speed_px: float                   # Euclidean speed
    motion_direction: str             # "Approaching", "Receding", "Stationary", etc.


class OpticalFlowTracker:
    """
    Lucas-Kanade Optical Flow Tracker for dynamic obstacles.

    Parameters
    ----------
    max_corners : int
        Maximum feature points to track per obstacle.
    quality_level : float
        Corner detection threshold.
    min_distance : float
        Minimum Euclidean distance between corners.
    """

    def __init__(
        self,
        max_corners: int = 50,
        quality_level: float = 0.3,
        min_distance: float = 7,
    ) -> None:
        self.feature_params = dict(
            maxCorners=max_corners,
            qualityLevel=quality_level,
            minDistance=min_distance,
            blockSize=7,
        )
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )

        self.prev_gray: Optional[np.ndarray] = None
        self.prev_points: Optional[np.ndarray] = None
        self.track_colors = np.random.randint(0, 255, (100, 3))

    def update(
        self,
        frame: np.ndarray,
        detections: List[dict],
    ) -> Tuple[np.ndarray, List[TrackedObstacle]]:
        """
        Updates optical flow across the current frame for detected obstacles.

        Parameters
        ----------
        frame : np.ndarray
            Current BGR video frame.
        detections : list of dict
            List of detected obstacles with 'bbox_xyxy' and 'class_name'.

        Returns
        -------
        Tuple[np.ndarray, List[TrackedObstacle]]
            Annotated motion-vector visualization frame and tracked obstacles list.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        vis_frame = frame.copy()
        tracked_obstacles: List[TrackedObstacle] = []

        if self.prev_gray is None:
            self.prev_gray = gray
            return vis_frame, tracked_obstacles

        for i, det in enumerate(detections):
            x1, y1, x2, y2 = [int(v) for v in det["bbox_xyxy"]]
            cls_name = det.get("class_name", "obstacle")

            # Extract obstacle region of interest
            roi_gray_prev = self.prev_gray[y1:y2, x1:x2]
            if roi_gray_prev.size == 0 or (y2 - y1) < 10 or (x2 - x1) < 10:
                continue

            # Detect Shi-Tomasi corners in previous frame ROI
            p0 = cv2.goodFeaturesToTrack(roi_gray_prev, mask=None, **self.feature_params)
            if p0 is None or len(p0) == 0:
                continue

            # Offset points to full frame coordinates
            p0[:, 0, 0] += x1
            p0[:, 0, 1] += y1

            # Calculate Lucas-Kanade optical flow
            p1, st, err = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, p0, None, **self.lk_params
            )

            if p1 is not None:
                good_new = p1[st == 1]
                good_old = p0[st == 1]

                if len(good_new) > 0:
                    displacements = good_new - good_old
                    mean_dx = float(np.mean(displacements[:, 0]))
                    mean_dy = float(np.mean(displacements[:, 1]))
                    speed = float(np.hypot(mean_dx, mean_dy))

                    # Classify motion
                    if speed < 1.0:
                        direction = "Static"
                    elif mean_dy > 1.5:
                        direction = "Looming / Approaching"
                    elif mean_dy < -1.5:
                        direction = "Receding"
                    elif mean_dx > 1.5:
                        direction = "Moving Right"
                    else:
                        direction = "Moving Left"

                    tracked_obstacles.append(
                        TrackedObstacle(
                            track_id=i + 1,
                            class_name=cls_name,
                            bbox_xyxy=[float(x) for x in [x1, y1, x2, y2]],
                            velocity_xy=(round(mean_dx, 2), round(mean_dy, 2)),
                            speed_px=round(speed, 2),
                            motion_direction=direction,
                        )
                    )

                    # Draw motion vectors (arrows)
                    for new, old in zip(good_new, good_old):
                        a, b = [int(v) for v in new.ravel()]
                        c, d = [int(v) for v in old.ravel()]
                        cv2.line(vis_frame, (c, d), (a, b), (0, 255, 255), 2)
                        cv2.circle(vis_frame, (a, b), 3, (0, 0, 255), -1)

                    # Display velocity badge
                    badge = f"V: ({mean_dx:+.1f}, {mean_dy:+.1f}) px | {direction}"
                    cv2.putText(
                        vis_frame,
                        badge,
                        (x1, max(20, y1 - 25)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

        self.prev_gray = gray
        return vis_frame, tracked_obstacles
