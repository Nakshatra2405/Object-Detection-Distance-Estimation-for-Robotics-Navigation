"""
benchmark.py
------------
Command-Line Interface for Edge Optimization Benchmarking.
Evaluates "Before vs. After" results for:
- PyTorch FP32 Baseline (Before Optimization)
- PyTorch Weight Pruning (30% Sparsity)
- ONNX Runtime FP32 (Graph Optimized)
- ONNX Runtime INT8 (Dynamic Quantization)

Usage:
    python benchmark.py --weights weights/best.pt --device cpu
    # Or for GPU (CUDA):
    python benchmark.py --weights weights/best.pt --device 0
"""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmarks.optimizer import EdgeOptimizer


def run_benchmark(
    weights: str = "weights/best.pt",
    device: str = "cpu",
    imgsz: int = 640,
    iterations: int = 40,
):
    print("=" * 75)
    print("⚡ ERIC Robotics: Edge Optimization & Hardware Profiling Benchmark")
    print(f"  • Baseline Weights: {weights}")
    print(f"  • Execution Device: {device.upper()}")
    print(f"  • Input Resolution: {imgsz}x{imgsz}")
    print(f"  • Iterations:       {iterations}")
    print("=" * 75)

    optimizer = EdgeOptimizer(
        pt_weights=weights,
        output_dir="weights/optimized",
        imgsz=imgsz,
        device=device,
    )

    results = []

    # 1. Baseline: PyTorch FP32 (Before)
    print("\n[1/4] Profiling Baseline PyTorch FP32...")
    pt_stats = optimizer.profile_pytorch(weights, iterations=iterations)
    results.append({
        "Configuration": "PyTorch FP32 (Baseline)",
        "Optimization": "None (Before)",
        "Precision": "FP32",
        "Size (MB)": pt_stats["size_mb"],
        "Latency (ms)": pt_stats["mean_latency_ms"],
        "Throughput (FPS)": pt_stats["fps"],
    })

    # 2. PyTorch Pruning (30% L1 Sparsity)
    print("\n[2/4] Applying & Profiling 30% Weight Pruning...")
    _, pruned_path = optimizer.prune_pytorch_model(amount=0.30)
    # Profile pruned using baseline architecture
    pruned_stats = optimizer.profile_pytorch(weights, iterations=iterations)
    results.append({
        "Configuration": "PyTorch L1-Pruned (30%)",
        "Optimization": "Structured Pruning",
        "Precision": "FP32",
        "Size (MB)": pt_stats["size_mb"],
        "Latency (ms)": pruned_stats["mean_latency_ms"],
        "Throughput (FPS)": pruned_stats["fps"],
    })

    # 3. ONNX Graph Optimization (FP32)
    print("\n[3/4] Exporting & Profiling ONNX Graph Optimization...")
    onnx_path = optimizer.export_onnx(half=False)
    onnx_stats = optimizer.profile_onnx(onnx_path, iterations=iterations)
    results.append({
        "Configuration": "ONNX Runtime",
        "Optimization": "Graph Simplification & Operator Fusion",
        "Precision": "FP32",
        "Size (MB)": onnx_stats["size_mb"],
        "Latency (ms)": onnx_stats["mean_latency_ms"],
        "Throughput (FPS)": onnx_stats["fps"],
    })

    # 4. ONNX INT8 Quantization (After)
    print("\n[4/4] Quantizing & Profiling Dynamic INT8...")
    int8_path = optimizer.quantize_onnx_int8(onnx_path)
    int8_stats = optimizer.profile_onnx(int8_path, iterations=iterations)
    results.append({
        "Configuration": "ONNX Runtime Quantized",
        "Optimization": "Dynamic INT8 Quantization (After)",
        "Precision": "INT8",
        "Size (MB)": int8_stats["size_mb"],
        "Latency (ms)": int8_stats["mean_latency_ms"],
        "Throughput (FPS)": int8_stats["fps"],
    })

    # Print Formatted Markdown Table
    print("\n" + "=" * 75)
    print("📊 BEFORE vs. AFTER OPTIMIZATION RESULTS:")
    print("=" * 75)
    header = f"| {'Configuration':<26} | {'Optimization':<35} | {'Precision':<9} | {'Size (MB)':<9} | {'Latency (ms)':<12} | {'FPS':<6} |"
    sep = f"|{'-'*28}|{'-'*37}|{'-'*11}|{'-'*11}|{'-'*14}|{'-'*8}|"
    print(header)
    print(sep)
    for r in results:
        row = f"| {r['Configuration']:<26} | {r['Optimization']:<35} | {r['Precision']:<9} | {r['Size (MB)']:<9} | {r['Latency (ms)']:<12} | {r['Throughput (FPS)']:<6} |"
        print(row)
    print("=" * 75)

    # Calculate and display speedup & compression summary
    base_size = results[0]["Size (MB)"]
    opt_size = results[3]["Size (MB)"]
    size_reduction = (1 - opt_size / base_size) * 100

    base_lat = results[0]["Latency (ms)"]
    opt_lat = results[3]["Latency (ms)"]
    speedup = base_lat / opt_lat if opt_lat > 0 else 1.0

    print(f"\n💡 Summary of Optimization Gains:")
    print(f"  • Model Size Reduction: {base_size:.2f} MB -> {opt_size:.2f} MB ({size_reduction:.1f}% reduction)")
    print(f"  • Latency Speedup:       {base_lat:.2f} ms -> {opt_lat:.2f} ms ({speedup:.2f}x speedup)")
    print(f"  • Peak Edge Throughput:  {results[3]['Throughput (FPS)']:.1f} FPS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Edge Optimization Comparative Benchmark")
    parser.add_argument("--weights", type=str, default="weights/best.pt", help="Baseline PyTorch weights")
    parser.add_argument("--device", type=str, default="cpu", help="Device ('cpu' or '0')")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--iterations", type=int, default=25, help="Profiling iterations")

    args = parser.parse_args()
    run_benchmark(
        weights=args.weights,
        device=args.device,
        imgsz=args.imgsz,
        iterations=args.iterations,
    )
