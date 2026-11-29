"""
Epipolar Geometry and Disparity-Depth Derivation for Stereo Robotics Navigation.
Provides rigorous mathematical formulation and reference implementation.
"""

import numpy as np


class StereoDepthModel:
    """
    Epipolar Geometry Formulation:
    -----------------------------
    For a calibrated rectified stereo camera pair with baseline B and focal length f:
    
    1. Left optical center: O_L = (0, 0, 0)
    2. Right optical center: O_R = (B, 0, 0)
    3. Projection:
         x_L = f * (X / Z)
         x_R = f * ((X - B) / Z)
    
    4. Disparity (d):
         d = x_L - x_R = f * (B / Z)
    
    5. Depth (Z):
         Z = (f * B) / d
    """

    def __init__(self, focal_length_px: float = 1100.0, baseline_m: float = 0.20):
        self.f = focal_length_px
        self.B = baseline_m

    def disparity_to_depth(self, disparity_px: float) -> float:
        """Computes depth Z from horizontal disparity d."""
        if disparity_px <= 0.01:
            return float("inf")
        return (self.f * self.B) / disparity_px

    def depth_to_disparity(self, depth_m: float) -> float:
        """Computes expected disparity d for a known depth Z."""
        if depth_m <= 0.01:
            return float("inf")
        return (self.f * self.B) / depth_m

    def depth_uncertainty(self, depth_m: float, disparity_err_px: float = 0.5) -> float:
        """
        Derivation of depth error propagation:
            dZ/dd = - (f * B) / (d^2) = - (Z^2) / (f * B)
            |delta_Z| = (Z^2 / (f * B)) * delta_d
        Illustrates why stereo depth error grows quadratically with distance.
        """
        return (depth_m ** 2 / (self.f * self.B)) * disparity_err_px
