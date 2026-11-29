"""
Comprehensive Pipeline Demo for ERIC Robotics Assignment.
Performs:
1. Object detection on navigation camera feed (YOLO11)
2. Monocular distance estimation (Pinhole & Object Priors)
3. Visual annotation format: "Cone, 1.5m", "Stop Sign, 3.2m"
4. Generates output annotated images in outputs/
"""

import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import yaml
import cv2
import numpy as np

from src.models.detector import RoboticsDetector
from src.geometry.distance_estimator import DistanceEstimator


def run_pipeline(
    image_path: str,
    model_path: str = "yolo11n.pt",
    config_path: str = "configs/camera_priors.yaml",
    output_dir: str = "outputs"
):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Load configuration
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    estimator = DistanceEstimator(config)
    detector = RoboticsDetector(model_path=model_path, conf_threshold=0.20)

    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image at {image_path}")

    h, w, _ = img.shape
    detections = detector.predict(img)
    print(f"[Pipeline] Found {len(detections)} candidate detections.")

    # Color palette
    colors = {
        "traffic_cone": (0, 140, 255),  # Orange
        "barrier": (0, 0, 220),         # Red
        "stop_sign": (50, 50, 255),      # Bright Red
    }
    default_color = (0, 255, 0)

    results_summary = []

    for det in detections:
        cls_name = det["class_name"]
        bbox = det["bbox"]
        conf = det["confidence"]

        # Run distance estimation
        est = estimator.estimate(cls_name, bbox)
        annotation = est["annotation"]  # e.g., "Cone, 1.5m"
        depth_m = est["depth_m"]
        x, y, z = est["coords_3d"]

        results_summary.append({
            "class": cls_name,
            "confidence": conf,
            "annotation": annotation,
            "depth_m": depth_m,
            "3D_coords": (x, y, z),
            "bbox": bbox
        })

        # Draw bounding box & annotation
        x1, y1, x2, y2 = map(int, bbox)
        color = colors.get(cls_name, default_color)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Label background pill
        label_text = f"{annotation} ({conf:.2f})"
        font_scale = 0.6
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        
        cv2.rectangle(img, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, max(0, y1)), color, -1)
        cv2.putText(
            img,
            label_text,
            (x1 + 3, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness
        )

        # Optional: Print 3D coordinate tag at base
        coord_text = f"X:{x:+.1f}m Z:{z:.1f}m"
        cv2.putText(img, coord_text, (x1, y2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

    # Save result
    out_filename = Path(image_path).stem + "_annotated.jpg"
    out_path = Path(output_dir) / out_filename
    cv2.imwrite(str(out_path), img)
    print(f"[Pipeline] Annotated image saved to: {out_path}")

    return results_summary, str(out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ERIC Robotics - Object Detection & Distance Estimation")
    parser.add_argument("--image", type=str, default="data/bdd100k_yolo/images/val/robot_nav_val_0000.jpg")
    parser.add_argument("--model", type=str, default="yolo11n.pt")
    args = parser.parse_args()

    results, saved_path = run_pipeline(args.image, model_path=args.model)
    for r in results:
        print(f" -> Detected: {r['annotation']} | Confidence: {r['confidence']} | 3D: {r['3D_coords']}")
