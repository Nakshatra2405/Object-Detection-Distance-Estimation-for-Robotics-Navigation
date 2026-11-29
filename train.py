"""
train.py
--------
Fine-tunes YOLO11 on the robotics dataset (Barricades, Cones, traffic Sign boards)
using transfer learning from the pre-trained COCO checkpoint.

Usage:
    python train.py --epochs 10 --batch 16 --imgsz 640 --device cpu
    # Or on GPU:
    python train.py --epochs 10 --batch 16 --imgsz 640 --device 0
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def train(
    data_yaml: str = "dataset/data.yaml",
    model_name: str = "yolo11n.pt",
    epochs: int = 10,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "cpu",
    project: str = "runs/train",
    name: str = "yolo11_robotics",
):
    print("=" * 60)
    print("🚀 Starting YOLO11 Fine-Tuning for Robotics Navigation")
    print(f"  • Model checkpoint: {model_name}")
    print(f"  • Dataset config:   {data_yaml}")
    print(f"  • Epochs:           {epochs}")
    print(f"  • Image size:       {imgsz}")
    print(f"  • Batch size:       {batch}")
    print(f"  • Device:           {device}")
    print("=" * 60)

    # 1. Load pretrained YOLO11 model
    model = YOLO(model_name)

    # 2. Train with transfer learning and robotics-focused augmentations
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        exist_ok=True,
        pretrained=True,
        # Optimization & Regularization
        optimizer="auto",
        lr0=0.01,
        lrf=0.01,
        warmup_epochs=2.0,
        # Edge/Robotics Augmentation (lighting, perspective, scale)
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        # Performance
        workers=4,
        save=True,
        save_period=-1,
        plots=True,
        verbose=True,
    )

    print("\n" + "=" * 60)
    print("✅ Training Complete!")
    best_weights = Path(project) / name / "weights" / "best.pt"
    print(f"  • Best weights saved to: {best_weights}")
    print("=" * 60)

    # 3. Run validation evaluation on the validation split
    print("\n🔍 Running final evaluation on validation set...")
    metrics = model.val()
    print(f"  • mAP50:    {metrics.box.map50:.4f}")
    print(f"  • mAP50-95: {metrics.box.map:.4f}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLO11 on Robotics Dataset")
    parser.add_argument("--data", type=str, default="dataset/data.yaml", help="Path to data.yaml")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Pretrained model checkpoint")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default="cpu", help="Device ('cpu' or '0')")
    parser.add_argument("--name", type=str, default="yolo11_robotics", help="Experiment name")

    args = parser.parse_args()

    train(
        data_yaml=args.data,
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
    )
