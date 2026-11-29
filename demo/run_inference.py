"""
demo/run_inference.py
---------------------
Runs end-to-end perception (Object Detection + Geometric Distance Estimation)
on single images, directories, or video streams.

Annotates bounding boxes matching the exact assignment specification:
    "Cone, 1.5m"
    "Stop Sign, 3.2m"
    "Barricade, 2.1m"

Usage:
    python demo/run_inference.py --weights weights/best.pt --source dataset/images/test/ --max-images 10
"""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
from src.models.detector import RoboticsDetector
from src.utils.visualization import draw_detections


def run_inference(
    weights: str = "weights/best.pt",
    source: str = "dataset/images/test/",
    output_dir: str = "runs/inference_output",
    config_path: str = "configs/camera_priors.yaml",
    conf_threshold: float = 0.25,
    distance_method: str = "similar_triangles",
    device: str = "cpu",
    max_images: int = 15,
):
    print("=" * 65)
    print("🤖 ERIC Robotics: End-to-End Perception & Distance Estimation")
    print(f"  • Model:            {weights}")
    print(f"  • Input Source:     {source}")
    print(f"  • Output Directory: {output_dir}")
    print(f"  • Distance Method:  {distance_method}")
    print(f"  • Conf Threshold:   {conf_threshold}")
    print(f"  • Device:           {device}")
    print("=" * 65)

    detector = RoboticsDetector(
        weights=weights,
        config_path=config_path,
        conf_threshold=conf_threshold,
        device=device,
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    src_path = Path(source)
    if src_path.is_file():
        image_files = [src_path]
    elif src_path.is_dir():
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        image_files = [p for p in src_path.iterdir() if p.suffix.lower() in valid_exts]
        if max_images > 0:
            image_files = image_files[:max_images]
    else:
        raise FileNotFoundError(f"Source path '{source}' not found.")

    print(f"\nProcessing {len(image_files)} image(s)...")

    total_detections = 0
    for i, img_file in enumerate(image_files, 1):
        img = cv2.imread(str(img_file))
        if img is None:
            continue

        detections = detector.predict(img, distance_method=distance_method)
        total_detections += len(detections)

        annotated_img = draw_detections(img, detections)

        save_file = out_path / f"annotated_{img_file.name}"
        cv2.imwrite(str(save_file), annotated_img)

        # Print console summary
        det_summary = [d["annotation_text"] for d in detections]
        summary_str = ", ".join(det_summary) if det_summary else "No obstacles"
        print(f"[{i:02d}/{len(image_files):02d}] {img_file.name[:30]:30s} -> Found: {summary_str}")

    print("\n" + "=" * 65)
    print(f"✅ Inference Complete! Processed {len(image_files)} images, found {total_detections} obstacles.")
    print(f"📁 Annotated frames saved to: {out_path.resolve()}")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Robotics Detection & Distance Estimation")
    parser.add_argument("--weights", type=str, default="weights/best.pt", help="Path to model weights (.pt or .onnx)")
    parser.add_argument("--source", type=str, default="dataset/images/test/", help="Image file or directory")
    parser.add_argument("--output", type=str, default="runs/inference_output", help="Output directory")
    parser.add_argument("--config", type=str, default="configs/camera_priors.yaml", help="Camera priors config")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--method", type=str, default="similar_triangles", choices=["similar_triangles", "ground_plane"], help="Distance estimation method")
    parser.add_argument("--device", type=str, default="cpu", help="Device ('cpu' or '0')")
    parser.add_argument("--max-images", type=int, default=10, help="Maximum images to process")

    args = parser.parse_args()

    run_inference(
        weights=args.weights,
        source=args.source,
        output_dir=args.output,
        config_path=args.config,
        conf_threshold=args.conf,
        distance_method=args.method,
        device=args.device,
        max_images=args.max_images,
    )
