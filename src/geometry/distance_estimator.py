"""
src/geometry/distance_estimator.py
----------------------------------
Monocular 3D distance and position estimation for robotics navigation.

Implements two complementary geometric formulations:
1. Pinhole Camera Model (Similar Triangles):
     Z = (fy * H_real) / h_bbox_px
     X = ((u_center - cx) * Z) / fx

2. Ground-Plane Ray Intersection (for ground-contact obstacles):
     Z_ground = H_cam / tan(theta_pitch + arctan((v_bottom - cy) / fy))
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import yaml


@dataclass
class DistanceEstimate:
    """Estimated 3D position and distance for a detected object."""
    distance_m: float       # Radial / Euclidean distance: sqrt(X^2 + Z^2) (metres)
    depth_z_m: float        # Longitudinal forward distance Z (metres)
    lateral_x_m: float      # Lateral horizontal offset X (metres, + is right, - is left)
    method: str             # "similar_triangles" or "ground_plane"
    annotation_text: str    # Formatted annotation string: e.g. "Cone, 1.5m"


class DistanceEstimator:
    """
    Computes real-world distance and 3D camera-frame coordinates (X, Y, Z)
    from 2D bounding boxes using geometric priors.

    Parameters
    ----------
    config_path : str | Path
        Path to camera_priors.yaml containing intrinsics and object heights.
    """

    def __init__(self, config_path: Union[str, Path] = "configs/camera_priors.yaml") -> None:
        self.config_path = Path(config_path)
        self._load_config()

    def _load_config(self) -> None:
        """Load camera intrinsics, mounting parameters, and height priors."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found at: {self.config_path}")

        with open(self.config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        cam = cfg.get("camera", {})
        self.fx: float = float(cam.get("fx", 800.0))
        self.fy: float = float(cam.get("fy", 800.0))
        self.cx: float = float(cam.get("cx", 640.0))
        self.cy: float = float(cam.get("cy", 360.0))
        self.img_w: int = int(cam.get("image_width", 1280))
        self.img_h: int = int(cam.get("image_height", 720))

        mount = cfg.get("mount", {})
        self.mount_height: float = float(mount.get("height", 1.2))
        self.pitch_rad: float = math.radians(float(mount.get("pitch_deg", 0.0)))

        # Physical height priors in metres
        self.object_heights: Dict[str, float] = cfg.get(
            "object_heights",
            {
                "Barricades": 0.90,
                "Cones": 0.70,
                "traffic Sign boards": 0.75,
            },
        )

        # Mapping for clean display strings
        self.display_names = {
            "Cones": "Cone",
            "traffic Sign boards": "Stop Sign",
            "Barricades": "Barricade",
        }

    def estimate_distance_similar_triangles(
        self,
        class_name: str,
        bbox_xyxy: Union[np.ndarray, list, tuple],
    ) -> DistanceEstimate:
        """
        Estimate distance using pinhole geometry (similar triangles).

        Derivation:
            h_bbox / fy = H_real / Z
            => Z = (fy * H_real) / h_bbox

        Parameters
        ----------
        class_name : str
            Class label (e.g. "Cones", "traffic Sign boards", "Barricades").
        bbox_xyxy : array-like
            Bounding box coordinates [x1, y1, x2, y2] in pixels.

        Returns
        -------
        DistanceEstimate
            Structured distance and coordinates.
        """
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        h_bbox = max(1.0, y2 - y1)
        w_bbox = max(1.0, x2 - x1)
        u_center = (x1 + x2) / 2.0

        # Retrieve prior height (default to 0.7m if unknown)
        h_real = self.object_heights.get(class_name, 0.70)

        # Longitudinal depth Z
        depth_z = (self.fy * h_real) / h_bbox

        # Lateral offset X (+ is right, - is left of optical axis)
        lateral_x = ((u_center - self.cx) * depth_z) / self.fx

        # Radial Euclidean distance in ground/robot horizontal plane
        distance = math.sqrt(lateral_x**2 + depth_z**2)

        # Clean display label
        label = self.display_names.get(class_name, class_name)
        annotation_text = f"{label}, {distance:.1f}m"

        return DistanceEstimate(
            distance_m=round(distance, 2),
            depth_z_m=round(depth_z, 2),
            lateral_x_m=round(lateral_x, 2),
            method="similar_triangles",
            annotation_text=annotation_text,
        )

    def estimate_distance_ground_plane(
        self,
        class_name: str,
        bbox_xyxy: Union[np.ndarray, list, tuple],
    ) -> DistanceEstimate:
        """
        Estimate distance by intersecting the bottom edge of the bounding box
        with the flat ground plane.

        Derivation:
            angle_from_center = arctan((v_bottom - cy) / fy)
            total_angle = theta_pitch + angle_from_center
            Z_ground = H_cam / tan(total_angle)
        """
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        v_bottom = y2
        u_center = (x1 + x2) / 2.0

        # Angle below optical axis
        alpha = math.atan2(v_bottom - self.cy, self.fy)
        total_angle = self.pitch_rad + alpha

        # Avoid division by zero or negative angles (above horizon)
        if total_angle <= 0.01:
            # Fallback to similar triangles if object base is near or above horizon
            return self.estimate_distance_similar_triangles(class_name, bbox_xyxy)

        depth_z = self.mount_height / math.tan(total_angle)
        lateral_x = ((u_center - self.cx) * depth_z) / self.fx
        distance = math.sqrt(lateral_x**2 + depth_z**2)

        label = self.display_names.get(class_name, class_name)
        annotation_text = f"{label}, {distance:.1f}m"

        return DistanceEstimate(
            distance_m=round(distance, 2),
            depth_z_m=round(depth_z, 2),
            lateral_x_m=round(lateral_x, 2),
            method="ground_plane",
            annotation_text=annotation_text,
        )

    def estimate(
        self,
        class_name: str,
        bbox_xyxy: Union[np.ndarray, list, tuple],
        method: str = "similar_triangles",
    ) -> DistanceEstimate:
        """Unified dispatch for distance estimation."""
        if method == "ground_plane":
            return self.estimate_distance_ground_plane(class_name, bbox_xyxy)
        return self.estimate_distance_similar_triangles(class_name, bbox_xyxy)
