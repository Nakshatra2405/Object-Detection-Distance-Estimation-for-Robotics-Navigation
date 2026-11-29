import unittest
import numpy as np
from src.geometry.epipolar_derivation import StereoDepthModel
from src.geometry.homography_bev import HomographyBEV


class TestExtraCredits(unittest.TestCase):
    def test_epipolar_derivation(self):
        model = StereoDepthModel(focal_length_px=1000.0, baseline_m=0.20)
        # f * B = 200. If disparity = 20 px => depth = 200 / 20 = 10.0m
        depth = model.disparity_to_depth(20.0)
        self.assertAlmostEqual(depth, 10.0, delta=0.01)

        disp = model.depth_to_disparity(10.0)
        self.assertAlmostEqual(disp, 20.0, delta=0.01)

    def test_homography_bev_projection(self):
        bev = HomographyBEV()
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        warped = bev.warp_to_bev(img)
        self.assertEqual(warped.shape, (600, 600, 3))
        
        # Test point projection
        px, py = bev.project_point_to_bev(640, 500)
        self.assertTrue(0 <= px <= 600)
        self.assertTrue(0 <= py <= 600)


if __name__ == "__main__":
    unittest.main()
