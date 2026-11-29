"""
src/geometry/epipolar_derivation.py
-----------------------------------
Epipolar Geometry, Stereo Disparity, and Depth Derivation.

Provides:
1. Mathematical derivation and simulation for stereo disparity-to-depth:
       Z = (f * B) / d
2. Disparity sensitivity and depth error propagation:
       |dZ| = (Z^2 / (f * B)) * |dd|
3. Comparison between stereo disparity depth and monocular pinhole priors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass
class StereoEstimate:
    """Stereo estimation output."""
    disparity_px: float
    depth_m: float
    error_sensitivity_m: float  # Absolute depth error per 1-pixel disparity error


class EpipolarGeometryDerivation:
    """
    Epipolar Geometry and Depth Estimation engine.

    Parameters
    ----------
    focal_length_px : float
        Camera focal length in pixels (f).
    baseline_m : float
        Inter-camera distance (baseline B) in metres.
    """

    def __init__(self, focal_length_px: float = 800.0, baseline_m: float = 0.20) -> None:
        self.f = float(focal_length_px)
        self.B = float(baseline_m)

    def disparity_to_depth(self, disparity_px: float) -> float:
        """
        Computes 3D depth Z from disparity d.

        Derivation:
            Left projection:  x_L = f * (X / Z)
            Right projection: x_R = f * ((X - B) / Z)
            Disparity:        d = x_L - x_R = f * B / Z
            => Z = (f * B) / d
        """
        if disparity_px <= 0.0:
            raise ValueError("Disparity must be strictly positive (object must be in front of cameras).")
        return (self.f * self.B) / disparity_px

    def depth_to_disparity(self, depth_m: float) -> float:
        """Inverse: computes expected disparity for a given depth Z."""
        if depth_m <= 0.0:
            raise ValueError("Depth must be strictly positive.")
        return (self.f * self.B) / depth_m

    def depth_error_sensitivity(self, depth_m: float, delta_disparity_px: float = 1.0) -> float:
        """
        Error propagation analysis:
            dZ/dd = - (f * B) / d^2 = - Z^2 / (f * B)
            => |delta_Z| approx (Z^2 / (f * B)) * |delta_d|

        Shows that depth error grows quadratically (Z^2) with distance.
        """
        return ((depth_m**2) / (self.f * self.B)) * delta_disparity_px

    def compute_stereo_estimate(self, disparity_px: float) -> StereoEstimate:
        """Full stereo estimate with uncertainty propagation."""
        z = self.disparity_to_depth(disparity_px)
        sensitivity = self.depth_error_sensitivity(z, delta_disparity_px=1.0)
        return StereoEstimate(
            disparity_px=round(disparity_px, 2),
            depth_m=round(z, 2),
            error_sensitivity_m=round(sensitivity, 3),
        )

    def generate_depth_disparity_curve(
        self,
        min_depth: float = 1.0,
        max_depth: float = 30.0,
        steps: int = 50,
    ) -> Dict[str, np.ndarray]:
        """
        Generates curve data for plotting depth vs. disparity and error bounds.
        """
        depths = np.linspace(min_depth, max_depth, steps)
        disparities = np.array([self.depth_to_disparity(z) for z in depths])
        errors = np.array([self.depth_error_sensitivity(z, 1.0) for z in depths])

        return {
            "depth_m": depths,
            "disparity_px": disparities,
            "error_per_px_m": errors,
        }
