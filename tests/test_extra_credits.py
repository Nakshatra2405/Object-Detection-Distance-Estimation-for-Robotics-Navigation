"""
tests/test_extra_credits.py
---------------------------
Unit tests for Extra Credit modules:
1. Epipolar Geometry and Disparity Derivation
2. Homography / Bird's-Eye View (BEV) IPM Transformer
"""

import unittest
import numpy as np

from src.geometry.epipolar_derivation import EpipolarGeometryDerivation
from src.geometry.homography_bev import BirdEyeViewTransformer


class TestExtraCredits(unittest.TestCase):

    def setUp(self):
        self.epipolar = EpipolarGeometryDerivation(focal_length_px=800.0, baseline_m=0.20)
        self.bev = BirdEyeViewTransformer(image_size=(1280, 720), bev_size=(600, 800))

    def test_epipolar_disparity_to_depth(self):
        """Test Z = (f * B) / d calculation."""
        # f = 800, B = 0.20 => f * B = 160
        # If disparity = 16px => Z = 160 / 16 = 10.0m
        z = self.epipolar.disparity_to_depth(16.0)
        self.assertAlmostEqual(z, 10.0, delta=0.01)

    def test_epipolar_quadratic_error_propagation(self):
        """Test that depth error sensitivity scales quadratically with depth."""
        err_at_5m = self.epipolar.depth_error_sensitivity(5.0, 1.0)
        err_at_10m = self.epipolar.depth_error_sensitivity(10.0, 1.0)

        # Ratio of errors should be (10 / 5)^2 = 4.0
        self.assertAlmostEqual(err_at_10m / err_at_5m, 4.0, delta=0.01)

    def test_bev_transform_shape(self):
        """Test BEV image warping output shape."""
        dummy_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        bev_img = self.bev.warp_image(dummy_img)

        self.assertEqual(bev_img.shape, (800, 600, 3))


if __name__ == "__main__":
    unittest.main()
