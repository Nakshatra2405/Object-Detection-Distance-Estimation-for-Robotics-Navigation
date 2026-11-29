"""
Optical Flow and Temporal Tracking of Moving Obstacles across consecutive video frames.
Leverages Lucas-Kanade sparse optical flow to estimate obstacle velocity relative to the robot.
"""

import cv2
import numpy as np
from typing import List, Dict, Any, Tuple


class OpticalFlowTracker:
    """Tracks detected objects across frames and estimates motion vectors."""

    def __init__(self):
        # Parameters for Lucas-Kanade optical flow
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        self.feature_params = dict(
            maxCorners=20,
            qualityLevel=0.3,
            minDistance=7,
            blockSize=7
        )
        self.prev_gray = None
        self.prev_tracks = {}

    def track(self, current_frame: np.ndarray, bboxes: List[Tuple[float, float, float, float]]) -> List[Dict[str, Any]]:
        """
        Calculates optical flow within bounding boxes to determine obstacle motion (dx, dy).
        """
        curr_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        results = []

        if self.prev_gray is None:
            self.prev_gray = curr_gray
            return [{"motion_vector": (0.0, 0.0), "status": "initialized"} for _ in bboxes]

        for bbox in bboxes:
            x1, y1, x2, y2 = map(int, bbox)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(curr_gray.shape[1], x2), min(curr_gray.shape[0], y2)

            roi_prev = self.prev_gray[y1:y2, x1:x2]
            p0 = cv2.goodFeaturesToTrack(roi_prev, mask=None, **self.feature_params)

            if p0 is not None and len(p0) > 0:
                p0[:, :, 0] += x1
                p0[:, :, 1] += y1
                p1, st, err = cv2.calcOpticalFlowPyrLK(self.prev_gray, curr_gray, p0, None, **self.lk_params)

                good_new = p1[st == 1]
                good_old = p0[st == 1]

                if len(good_new) > 0:
                    flow = good_new - good_old
                    mean_flow = np.mean(flow, axis=0)
                    results.append({
                        "motion_vector": (round(float(mean_flow[0]), 2), round(float(mean_flow[1]), 2)),
                        "status": "tracking",
                        "tracked_points": len(good_new)
                    })
                else:
                    results.append({"motion_vector": (0.0, 0.0), "status": "lost"})
            else:
                results.append({"motion_vector": (0.0, 0.0), "status": "static"})

        self.prev_gray = curr_gray
        return results
