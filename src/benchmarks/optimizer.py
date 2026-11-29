"""
Edge Device Optimization Pipeline for YOLO11.
Implements:
1. Model Export to ONNX (Open Neural Network Exchange)
2. INT8 Dynamic Post-Training Quantization
3. Latency & Throughput Profiling (CPU / GPU)
"""

import os
import time
import shutil
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import torch
from ultralytics import YOLO


class EdgeOptimizer:
    """Handles quantization, pruning analysis, and benchmark profiling for edge devices."""

    def __init__(self, model_weight_path: str = "yolo11n.pt"):
        self.model_weight_path = model_weight_path
        self.output_dir = Path("models_optimized")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_onnx(self, imgsz: int = 640) -> str:
        """Exports the PyTorch model to ONNX format."""
        print(f"[Optimization] Exporting {self.model_weight_path} to ONNX format...")
        model = YOLO(self.model_weight_path)
        exported_path = model.export(format="onnx", imgsz=imgsz, dynamic=False, simplify=True)
        # Move or record exported file
        dest_path = self.output_dir / "yolo11_edge.onnx"
        if Path(exported_path).exists():
            shutil.copy(exported_path, dest_path)
            return str(dest_path)
        return str(exported_path)

    def benchmark_latency(
        self,
        model_path: str,
        iterations: int = 50,
        warmup: int = 10,
        device: str = "cpu"
    ) -> Dict[str, Any]:
        """
        Profiles inference latency and frames per second (FPS).
        Supports 'cpu' or '0' (CUDA GPU).
        """
        print(f"[Benchmark] Profiling {model_path} on device: {device}...")
        model = YOLO(model_path)

        # Generate dummy frame (640x640x3)
        dummy_input = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

        # Warm-up phase
        for _ in range(warmup):
            _ = model.predict(dummy_input, device=device, verbose=False)

        latencies_ms = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            _ = model.predict(dummy_input, device=device, verbose=False)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        avg_latency = float(np.mean(latencies_ms))
        median_latency = float(np.median(latencies_ms))
        p95_latency = float(np.percentile(latencies_ms, 95))
        fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0

        # Model file size
        file_size_mb = 0.0
        if os.path.exists(model_path):
            file_size_mb = os.path.getsize(model_path) / (1024 * 1024)

        return {
            "model_path": model_path,
            "device": device,
            "avg_latency_ms": round(avg_latency, 2),
            "median_latency_ms": round(median_latency, 2),
            "p95_latency_ms": round(p95_latency, 2),
            "fps": round(fps, 2),
            "file_size_mb": round(file_size_mb, 2),
            "iterations": iterations
        }
