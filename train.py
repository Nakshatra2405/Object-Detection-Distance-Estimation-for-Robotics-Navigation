"""
Fine-tuning script for YOLO11 on Robotics Navigation Targets.
Usage:
    python train.py --epochs 10 --imgsz 640 --batch 8
"""

import argparse
from pathlib import Path
from src.utils.dataset_handler import BDD100KDatasetHandler
from src.models.detector import RoboticsDetector


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11 for Robotics Navigation")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Base model weight")
    parser.add_argument("--device", type=str, default="cpu", help="Device: 'cpu' or '0' for GPU")
    args = parser.parse_args()

    # Ensure dataset is ready
    dataset_handler = BDD100KDatasetHandler()
    dataset_handler.generate_synthetic_samples_if_empty(num_samples=40)
    data_yaml = dataset_handler.create_dataset_yaml()

    detector = RoboticsDetector(model_path=args.model)
    best_weight = detector.train_transfer_learning(
        data_yaml=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch_size=args.batch,
        project="runs/train",
        name="yolo11_robotics_nav"
    )
    print(f"[Done] Training complete. Model weights saved to: {best_weight}")


if __name__ == "__main__":
    main()
