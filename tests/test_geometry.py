import unittest
import yaml
from src.geometry.distance_estimator import DistanceEstimator


class TestDistanceEstimator(unittest.TestCase):
    def setUp(self):
        with open("configs/camera_priors.yaml", "r") as f:
            self.config = yaml.safe_load(f)
        self.estimator = DistanceEstimator(self.config)

    def test_similar_triangles_cone(self):
        # Cone: real height = 0.70m, fy = 1100 px
        # If distance = 2.0m, bbox_height should be (1100 * 0.70) / 2.0 = 385 px
        bbox_height = 385.0
        z = self.estimator.estimate_depth_similar_triangles(bbox_height, 0.70)
        self.assertAlmostEqual(z, 2.0, delta=0.05)

    def test_stop_sign_annotation(self):
        # Stop sign at ~3.2m
        # fy = 1100, H = 0.75m => bbox_height = (1100 * 0.75) / 3.2 = 257.8 px
        bbox = (500.0, 200.0, 757.8, 457.8)
        result = self.estimator.estimate("stop_sign", bbox, method="height")
        self.assertIn("Stop Sign", result["annotation"])
        self.assertIn("m", result["annotation"])
        self.assertAlmostEqual(result["depth_m"], 3.2, delta=0.1)

    def test_ground_plane_depth(self):
        # When v_bottom is below cy (360)
        # mount_height = 0.85m, cy = 360, fy = 1100
        # If delta_v = 200 => v_bottom = 560
        # alpha = atan(200 / 1100) = 0.1798 rad
        # z = 0.85 / tan(0.1798) = 4.675m
        z = self.estimator.estimate_depth_ground_plane(560.0)
        self.assertIsNotNone(z)
        self.assertAlmostEqual(z, 4.68, delta=0.1)


if __name__ == "__main__":
    unittest.main()
