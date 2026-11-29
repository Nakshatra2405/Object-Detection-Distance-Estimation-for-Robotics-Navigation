"""
tests/test_geometry.py
----------------------
Unit tests for monocular distance estimation formulations:
1. Pinhole Model (Similar Triangles)
2. Ground-Plane Ray Intersection
"""

import math
import unittest
from pathlib import Path

from src.geometry.distance_estimator import DistanceEstimator


class TestDistanceEstimator(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.config_path = "configs/camera_priors.yaml"
        cls.estimator = DistanceEstimator(cls.config_path)

    def test_similar_triangles_cone(self):
        """Test traffic cone distance calculation with known bbox."""
        # Prior height for Cone = 0.70m, fy = 800px
        # If bbox height = 100px: Z = (800 * 0.70) / 100 = 5.6m
        bbox = [600, 200, 680, 300]  # h = 100px
        est = self.estimator.estimate_distance_similar_triangles("Cones", bbox)

        self.assertAlmostEqual(est.depth_z_m, 5.6, delta=0.05)
        self.assertIn("Cone, 5.6m", est.annotation_text)

    def test_similar_triangles_stop_sign(self):
        """Test stop sign distance calculation with known bbox."""
        # Prior height for Sign = 0.75m, fy = 800px
        # If bbox height = 200px: Z = (800 * 0.75) / 200 = 3.0m
        bbox = [500, 100, 700, 300]  # h = 200px
        est = self.estimator.estimate_distance_similar_triangles("traffic Sign boards", bbox)

        self.assertAlmostEqual(est.depth_z_m, 3.0, delta=0.05)
        self.assertIn("Stop Sign, 3.0m", est.annotation_text)

    def test_lateral_offset_symmetry(self):
        """Test lateral offset X is 0 when centered on cx (640)."""
        bbox = [590, 200, 690, 300]  # center = 640 = cx
        est = self.estimator.estimate_distance_similar_triangles("Cones", bbox)

        self.assertAlmostEqual(est.lateral_x_m, 0.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
