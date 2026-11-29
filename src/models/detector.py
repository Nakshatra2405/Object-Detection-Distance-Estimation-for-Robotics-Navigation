"""
src/models/detector.py
----------------------
Unified Robotics Detector supporting:
1. PyTorch (.pt) inference via Ultralytics YOLO11
2. ONNX Runtime (.onnx) inference for edge optimization
3. Built-in distance estimation integration
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union

import cv2
import numpy as np
from ultralytics import YOLO

from src.geometry.distance_estimator import DistanceEstimator, DistanceEstimate


class RoboticsDetector:
    """
    Detector wrapper that runs object detection and computes monocular
    distance estimates in a single call.
    """

    CLASS_NAMES = ["Barricades", "Cones", "traffic Sign boards"]

    def __init__(
        self,
        weights: Union[str, Path] = "weights/best.pt",
        config_path: Union[str, Path] = "configs/camera_priors.yaml",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = "cpu",
    ) -> None:
        self.weights_path = Path(weights)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device

        # Load distance estimator
        self.estimator = DistanceEstimator(config_path)

        # Detect backend
        self.is_onnx = self.weights_path.suffix.lower() == ".onnx"
        if self.is_onnx:
            self._init_onnx()
        else:
            self._init_pytorch()

    def _init_pytorch(self) -> None:
        """Initialize Ultralytics PyTorch model."""
        self.model = YOLO(str(self.weights_path))
        self.backend = "PyTorch"

    def _init_onnx(self) -> None:
        """Initialize ONNX Runtime inference session."""
        import onnxruntime as ort

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self.device != "cpu"
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(str(self.weights_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.backend = "ONNXRuntime"

    def predict(
        self,
        image: np.ndarray,
        distance_method: str = "similar_triangles",
    ) -> List[dict]:
        """
        Run detection and distance estimation on a BGR image.

        Returns
        -------
        List[dict]
            Each detection contains:
            - 'bbox_xyxy': [x1, y1, x2, y2]
            - 'class_id': int
            - 'class_name': str
            - 'confidence': float
            - 'distance_m': float
            - 'depth_z_m': float
            - 'lateral_x_m': float
            - 'annotation_text': str (e.g. "Cone, 1.5m")
        """
        if self.is_onnx:
            return self._predict_onnx(image, distance_method)
        return self._predict_pytorch(image, distance_method)

    def _predict_pytorch(self, image: np.ndarray, distance_method: str) -> List[dict]:
        results = self.model.predict(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )

        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls_id = int(box.cls.item())
                conf = float(box.conf.item())
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                cls_name = self.CLASS_NAMES[cls_id] if cls_id < len(self.CLASS_NAMES) else str(cls_id)

                # Estimate distance
                est: DistanceEstimate = self.estimator.estimate(
                    class_name=cls_name,
                    bbox_xyxy=xyxy,
                    method=distance_method,
                )

                detections.append({
                    "bbox_xyxy": xyxy,
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": conf,
                    "distance_m": est.distance_m,
                    "depth_z_m": est.depth_z_m,
                    "lateral_x_m": est.lateral_x_m,
                    "annotation_text": est.annotation_text,
                })

        return detections

    def _predict_onnx(self, image: np.ndarray, distance_method: str) -> List[dict]:
        h_orig, w_orig = image.shape[:2]
        img_resized = cv2.resize(image, (640, 640))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        input_tensor = (img_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, ...]

        outputs = self.session.run(None, {self.input_name: input_tensor})[0]
        # Transpose from (1, 4+nc, 8400) -> (8400, 4+nc)
        preds = outputs[0].T

        detections = []
        boxes, scores, class_ids = [], [], []

        for p in preds:
            cx, cy, w, h = p[:4]
            class_scores = p[4:]
            max_cls_id = int(np.argmax(class_scores))
            max_score = float(class_scores[max_cls_id])

            if max_score >= self.conf_threshold:
                # Convert center-wh (in 640 space) to x1, y1, x2, y2 in original image space
                x1 = (cx - w / 2) * (w_orig / 640.0)
                y1 = (cy - h / 2) * (h_orig / 640.0)
                x2 = (cx + w / 2) * (w_orig / 640.0)
                y2 = (cy + h / 2) * (h_orig / 640.0)

                boxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
                scores.append(max_score)
                class_ids.append(max_cls_id)

        if boxes:
            indices = cv2.dnn.NMSBoxes(boxes, scores, self.conf_threshold, self.iou_threshold)
            for idx in indices:
                i = int(idx)
                bx, by, bw, bh = boxes[i]
                xyxy = [bx, by, bx + bw, by + bh]
                cls_id = class_ids[i]
                cls_name = self.CLASS_NAMES[cls_id] if cls_id < len(self.CLASS_NAMES) else str(cls_id)

                est: DistanceEstimate = self.estimator.estimate(
                    class_name=cls_name,
                    bbox_xyxy=xyxy,
                    method=distance_method,
                )

                detections.append({
                    "bbox_xyxy": xyxy,
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": scores[i],
                    "distance_m": est.distance_m,
                    "depth_z_m": est.depth_z_m,
                    "lateral_x_m": est.lateral_x_m,
                    "annotation_text": est.annotation_text,
                })

        return detections
