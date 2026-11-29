"""
Bird's-Eye View (BEV) Homography & Inverse Perspective Mapping (IPM).
Transforms camera ground perspective to a 2D top-down occupancy view for robot path planning.
"""

import cv2
import numpy as np
from typing import Tuple, List, Dict, Any


class HomographyBEV:
    """Computes and applies homography transformation from camera view to Bird's-Eye View."""

    def __init__(self, src_points: np.ndarray = None, dst_points: np.ndarray = None, output_size: Tuple[int, int] = (600, 600)):
        self.output_size = output_size
        w, h = output_size

        if src_points is None:
            # Default trapezoid on the road plane for 1280x720 perspective
            self.src_points = np.float32([
                [520, 420],   # Top-left (far)
                [760, 420],   # Top-right (far)
                [1100, 700],  # Bottom-right (near)
                [180, 700]    # Bottom-left (near)
            ])
        else:
            self.src_points = np.float32(src_points)

        if dst_points is None:
            # Top-down rectangle (BEV radar coordinate system)
            self.dst_points = np.float32([
                [w * 0.25, h * 0.1],  # Top-left
                [w * 0.75, h * 0.1],  # Top-right
                [w * 0.75, h * 0.9],  # Bottom-right
                [w * 0.25, h * 0.9]   # Bottom-left
            ])
        else:
            self.dst_points = np.float32(dst_points)

        # Compute Homography Matrix H
        self.H = cv2.getPerspectiveTransform(self.src_points, self.dst_points)

    def warp_to_bev(self, image: np.ndarray) -> np.ndarray:
        """Warps image to bird's-eye view."""
        return cv2.warpPerspective(image, self.H, self.output_size)

    def project_point_to_bev(self, x: float, y: float) -> Tuple[int, int]:
        """Maps a 2D image pixel (e.g. bottom-center of bounding box) to BEV space."""
        pt = np.array([[[x, y]]], dtype=np.float32)
        warped_pt = cv2.perspectiveTransform(pt, self.H)
        return int(warped_pt[0][0][0]), int(warped_pt[0][0][1])
