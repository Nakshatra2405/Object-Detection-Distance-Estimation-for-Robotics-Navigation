"""
Monocular Distance Estimation Module for Robotics Navigation.
Computes 3D distance and position relative to the camera/robot coordinate frame using:
1. Pinhole Camera Model (Similar Triangles via Object Priors)
2. Ground Plane Projection Model (Camera Height & Pitch Angle)
"""

import math
from typing import Dict, Any, Optional, Tuple


class DistanceEstimator:
    """
    Estimates distance to detected objects using pinhole geometric optics and ground plane constraints.
    Coordinate Frame:
      +X: Right
      +Y: Down (in image plane) or relative camera height
      +Z: Forward (optical axis / depth)
    """

    def __init__(self, config: Dict[str, Any]):
        cam_cfg = config.get("camera", {})
        self.fx = float(cam_cfg.get("fx", 1100.0))
        self.fy = float(cam_cfg.get("fy", 1100.0))
        self.cx = float(cam_cfg.get("cx", 640.0))
        self.cy = float(cam_cfg.get("cy", 360.0))
        self.image_width = int(cam_cfg.get("image_width", 1280))
        self.image_height = int(cam_cfg.get("image_height", 720))
        self.mount_height = float(cam_cfg.get("mount_height_m", 0.85))
        self.pitch_deg = float(cam_cfg.get("pitch_angle_deg", 0.0))
        self.pitch_rad = math.radians(self.pitch_deg)

        self.object_priors = config.get("object_priors", {})
        self._build_alias_lookup()

    def _build_alias_lookup(self):
        """Map class names and variations to prior specifications."""
        self.alias_map = {}
        for canonical_name, prior in self.object_priors.items():
            self.alias_map[canonical_name.lower()] = prior
            for alias in prior.get("aliases", []):
                self.alias_map[alias.lower()] = prior

    def get_prior(self, class_name: str) -> Optional[Dict[str, Any]]:
        clean_name = class_name.lower().strip().replace("-", " ").replace("_", " ")
        if clean_name in self.alias_map:
            return self.alias_map[clean_name]
        for key, prior in self.alias_map.items():
            if key in clean_name or clean_name in key:
                return prior
        return None

    def estimate_depth_similar_triangles(
        self,
        bbox_height_px: float,
        real_height_m: float
    ) -> float:
        """
        Derivation:
            h_bbox / fy = H_real / Z
            => Z = (fy * H_real) / h_bbox
        """
        if bbox_height_px <= 1.0:
            return float("inf")
        z = (self.fy * real_height_m) / bbox_height_px
        return max(0.1, float(z))

    def estimate_depth_ground_plane(self, v_bottom_px: float) -> Optional[float]:
        """
        Derivation for ground-contact objects:
            v_bottom is the contact point on the ground.
            elevation angle alpha = arctan((v_bottom - cy) / fy)
            Total declination = pitch + alpha
            Z = mount_height / tan(pitch + alpha)
        """
        delta_v = v_bottom_px - self.cy
        alpha = math.atan2(delta_v, self.fy)
        total_angle = self.pitch_rad + alpha

        # Must be looking below the horizon
        if total_angle <= 0.01:
            return None
        z = self.mount_height / math.tan(total_angle)
        return max(0.1, float(z))

    def compute_3d_coordinates(
        self,
        bbox: Tuple[float, float, float, float],
        depth_z: float
    ) -> Tuple[float, float, float]:
        """
        Back-project 2D bounding box center to 3D camera coordinates (X, Y, Z):
            X = (u_center - cx) * Z / fx
            Y = (v_center - cy) * Z / fy
        """
        x1, y1, x2, y2 = bbox
        u_center = (x1 + x2) / 2.0
        v_center = (y1 + y2) / 2.0

        x = (u_center - self.cx) * depth_z / self.fx
        y = (v_center - self.cy) * depth_z / self.fy
        return (round(x, 2), round(y, 2), round(depth_z, 2))

    def estimate(
        self,
        class_name: str,
        bbox: Tuple[float, float, float, float],
        method: str = "auto"
    ) -> Dict[str, Any]:
        """
        Main estimation entry point.
        bbox format: (x1, y1, x2, y2) in pixels
        method: 'auto' | 'height' | 'ground'
        """
        x1, y1, x2, y2 = bbox
        bbox_height = max(1.0, y2 - y1)
        bbox_width = max(1.0, x2 - x1)
        v_bottom = y2

        prior = self.get_prior(class_name)
        if prior is None:
            # Fallback prior if unknown class
            real_height = 0.70
            ground_contact = True
        else:
            real_height = prior.get("height_m", 0.70)
            ground_contact = prior.get("ground_contact", True)

        z_height = self.estimate_depth_similar_triangles(bbox_height, real_height)
        z_ground = None
        if ground_contact:
            z_ground = self.estimate_depth_ground_plane(v_bottom)

        if method == "ground" and z_ground is not None:
            final_z = z_ground
            used_method = "ground_plane"
        elif method == "height" or z_ground is None:
            final_z = z_height
            used_method = "similar_triangles_height"
        else:
            # Auto fusion: If both available and reliable, use weighted combination
            # Ground plane is robust for nearby obstacles; height is robust at medium range
            if 0.5 <= z_ground <= 15.0:
                final_z = 0.6 * z_ground + 0.4 * z_height
                used_method = "fused_hybrid"
            else:
                final_z = z_height
                used_method = "similar_triangles_height"

        coords_3d = self.compute_3d_coordinates(bbox, final_z)

        # Standard required annotation string, e.g., "Cone, 1.5m" or "Stop Sign, 3.2m"
        formatted_class = class_name.replace("_", " ").title()
        annotation_label = f"{formatted_class}, {final_z:.1f}m"

        return {
            "class_name": class_name,
            "annotation": annotation_label,
            "depth_m": round(final_z, 2),
            "coords_3d": coords_3d,
            "bbox_height_px": round(bbox_height, 1),
            "bbox_width_px": round(bbox_width, 1),
            "method_used": used_method,
            "z_height_est": round(z_height, 2),
            "z_ground_est": round(z_ground, 2) if z_ground is not None else None
        }
