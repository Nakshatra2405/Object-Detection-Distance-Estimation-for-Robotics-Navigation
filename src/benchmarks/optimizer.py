"""
src/benchmarks/optimizer.py
---------------------------
Edge optimization toolkit for YOLO11:
1. Export to ONNX with graph simplification
2. Post-training INT8 Dynamic Quantization via ONNX Runtime
3. Neural network weight pruning (PyTorch L1 unstructured sparsity)
4. Comparative latency & throughput (FPS) profiler
"""

from __future__ import annotations

import copy
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.utils.prune as prune
from ultralytics import YOLO


class EdgeOptimizer:
    """
    Handles model export, quantization, pruning, and comparative benchmarking.
    """

    def __init__(
        self,
        pt_weights: Union[str, Path] = "weights/best.pt",
        output_dir: Union[str, Path] = "weights/optimized",
        imgsz: int = 640,
        device: str = "cpu",
    ) -> None:
        self.pt_weights = Path(pt_weights)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.imgsz = imgsz
        self.device = device

        if not self.pt_weights.exists():
            raise FileNotFoundError(f"Weights file not found at: {self.pt_weights}")

    def export_onnx(self, half: bool = False) -> Path:
        """
        Exports PyTorch YOLO11 model to ONNX format with graph optimization.
        """
        print(f"\n📦 Exporting {self.pt_weights.name} to ONNX (half={half})...")
        model = YOLO(str(self.pt_weights))
        onnx_file = model.export(
            format="onnx",
            imgsz=self.imgsz,
            half=half,
            dynamic=False,
            simplify=True,
            device=self.device,
        )
        dst_path = self.output_dir / Path(onnx_file).name
        if Path(onnx_file).resolve() != dst_path.resolve():
            import shutil
            shutil.copy2(onnx_file, dst_path)
            onnx_file = str(dst_path)

        size_mb = os.path.getsize(onnx_file) / (1024 * 1024)
        print(f"✅ ONNX exported to: {onnx_file} ({size_mb:.2f} MB)")
        return Path(onnx_file)

    def quantize_onnx_int8(self, onnx_path: Union[str, Path]) -> Path:
        """
        Applies Dynamic INT8 Quantization to an ONNX model.
        Reduces model size by ~50-70% and accelerates integer compute on CPU edge hardware.
        """
        from onnxruntime.quantization import QuantType, quantize_dynamic

        onnx_path = Path(onnx_path)
        int8_path = self.output_dir / f"{onnx_path.stem}_int8.onnx"

        print(f"\n⚡ Applying Dynamic INT8 Quantization: {onnx_path.name} -> {int8_path.name}...")
        quantize_dynamic(
            model_input=str(onnx_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
        )

        orig_size = os.path.getsize(onnx_path) / (1024 * 1024)
        q_size = os.path.getsize(int8_path) / (1024 * 1024)
        reduction = (1 - (q_size / orig_size)) * 100
        print(f"✅ Quantized model saved: {int8_path.name} ({q_size:.2f} MB, {reduction:.1f}% size reduction)")
        return int8_path

    def prune_pytorch_model(self, amount: float = 0.30) -> Tuple[torch.nn.Module, Path]:
        """
        Applies L1-unstructured weight pruning to convolutional layers.
        Removes `amount` (e.g. 30%) of the smallest magnitude weights.
        """
        print(f"\n✂️ Applying L1-Norm Unstructured Pruning ({int(amount * 100)}% sparsity)...")
        yolo_wrapper = YOLO(str(self.pt_weights))
        model = copy.deepcopy(yolo_wrapper.model)

        total_zeros = 0
        total_elements = 0

        for name, module in model.named_modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                prune.l1_unstructured(module, name="weight", amount=amount)
                prune.remove(module, "weight")
                zeros = float(torch.sum(module.weight == 0))
                total = float(module.weight.nelement())
                total_zeros += zeros
                total_elements += total

        sparsity = (total_zeros / total_elements) * 100 if total_elements > 0 else 0
        pruned_path = self.output_dir / f"{self.pt_weights.stem}_pruned_{int(amount*100)}pct.pt"
        torch.save(model.state_dict(), str(pruned_path))

        print(f"✅ Pruning applied: Global Conv/Linear Sparsity = {sparsity:.1f}%")
        print(f"   Saved pruned state dict to: {pruned_path.name}")
        return model, pruned_path

    def profile_pytorch(
        self,
        weights_path: Union[str, Path],
        warmup: int = 10,
        iterations: int = 50,
    ) -> Dict[str, float]:
        """Profile latency and throughput for PyTorch model."""
        model = YOLO(str(weights_path))
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)

        # Warmup
        for _ in range(warmup):
            _ = model.predict(dummy, device=self.device, verbose=False)

        latencies = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            _ = model.predict(dummy, device=self.device, verbose=False)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)

        mean_ms = float(np.mean(latencies))
        fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
        size_mb = os.path.getsize(weights_path) / (1024 * 1024)

        return {
            "mean_latency_ms": round(mean_ms, 2),
            "std_latency_ms": round(float(np.std(latencies)), 2),
            "fps": round(fps, 1),
            "size_mb": round(size_mb, 2),
        }

    def profile_onnx(
        self,
        onnx_path: Union[str, Path],
        warmup: int = 10,
        iterations: int = 50,
    ) -> Dict[str, float]:
        """Profile latency and throughput for ONNX Runtime session."""
        import onnxruntime as ort

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self.device != "cpu"
            else ["CPUExecutionProvider"]
        )
        session = ort.InferenceSession(str(onnx_path), providers=providers)
        input_name = session.get_inputs()[0].name
        dummy_inp = np.zeros((1, 3, self.imgsz, self.imgsz), dtype=np.float32)

        # Warmup
        for _ in range(warmup):
            _ = session.run(None, {input_name: dummy_inp})

        latencies = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            _ = session.run(None, {input_name: dummy_inp})
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)

        mean_ms = float(np.mean(latencies))
        fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
        size_mb = os.path.getsize(onnx_path) / (1024 * 1024)

        return {
            "mean_latency_ms": round(mean_ms, 2),
            "std_latency_ms": round(float(np.std(latencies)), 2),
            "fps": round(fps, 1),
            "size_mb": round(size_mb, 2),
        }
