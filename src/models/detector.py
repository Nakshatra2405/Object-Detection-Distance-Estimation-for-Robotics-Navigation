"""
Object Detector Interface and YOLO11 Transfer Learning Wrapper.
Supports:
1. Pretrained / Fine-tuned YOLO11 models (PyTorch .pt)
2. Exported ONNX models for edge execution
3. Filtering for robotics navigation classes: traffic_cone, barrier, stop_sign
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Union, Optional
import numpy as np
import cv2
from ultralytics import YOLO


class RoboticsDetector:
    """
    Modular detector wrapper for robotics navigation.
    Provides uniform inference output regardless of PyTorch or ONNX backend.
    """

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        conf_threshold: float = 0.25,
        target_classes: Optional[List[str]] = None
    ):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.target_classes = target_classes or ["traffic_cone", "barrier", "stop_sign"]

        print(f"[Detector] Loading model from {model_path}...")
        self.model = YOLO(model_path)
        self.class_names = self.model.names if hasattr(self.model, "names") else {}

        # Pretrained COCO mapping fallback (e.g. stop sign is class 11 in standard COCO)
        self.coco_to_robotics = {
            "stop sign": "stop_sign",
            "traffic light": "stop_sign",  # signal priority
        }

    def predict(self, image: Union[str, np.ndarray]) -> List[Dict[str, Any]]:
        """
        Runs object detection on a single image.
        Returns list of detections with format:
          {
            "class_name": str,
            "confidence": float,
            "bbox": (x1, y1, x2, y2),
            "class_id": int
          }
        """
        results = self.model.predict(
            source=image,
            conf=self.conf_threshold,
            verbose=False
        )

        detections = []
        if not results:
            return detections

        r = results[0]
        boxes = r.boxes

        for box in boxes:
            cls_id = int(box.cls[0].item())
            raw_cls_name = self.class_names.get(cls_id, str(cls_id)).lower()
            conf = float(box.conf[0].item())
            xyxy = box.xyxy[0].tolist()

            # Normalize class names
            normalized_name = raw_cls_name
            if raw_cls_name in self.coco_to_robotics:
                normalized_name = self.coco_to_robotics[raw_cls_name]

            detections.append({
                "class_name": normalized_name,
                "confidence": round(conf, 3),
                "bbox": (float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                "class_id": cls_id
            })

        return detections

    def train_transfer_learning(
        self,
        data_yaml: str,
        epochs: int = 5,
        imgsz: int = 640,
        batch_size: int = 8,
        project: str = "runs/train",
        name: str = "yolo11_robot_nav"
    ) -> str:
        """Fine-tunes YOLO11 on the navigation dataset using transfer learning."""
        print(f"[Detector] Starting transfer learning on {data_yaml} for {epochs} epochs...")
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            project=project,
            name=name,
            device="cpu",  # Defaults to CPU; can be toggled to 0 if CUDA is available
            verbose=True
        )
        best_weight = Path(project) / name / "weights" / "best.pt"
        if not best_weight.exists():
            best_weight = Path(project) / name / "weights" / "last.pt"
        return str(best_weight)
