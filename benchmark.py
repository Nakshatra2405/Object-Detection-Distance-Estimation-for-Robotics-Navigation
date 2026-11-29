"""
Benchmark Harness for Edge Optimization.
Compares PyTorch FP32 vs Exported ONNX on CPU (and optionally GPU).
Generates benchmark results table for the report.
"""

import argparse
import json
from pathlib import Path
from src.benchmarks.optimizer import EdgeOptimizer


def main():
    parser = argparse.ArgumentParser(description="Profile Edge Inference Benchmarks")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Path to base model")
    parser.add_argument("--device", type=str, default="cpu", help="'cpu' or '0' (for GPU)")
    parser.add_argument("--iterations", type=int, default=30, help="Number of benchmark iterations")
    args = parser.parse_args()

    optimizer = EdgeOptimizer(model_weight_path=args.model)

    print("--- 1. Profiling PyTorch Base Model ---")
    pt_stats = optimizer.benchmark_latency(args.model, iterations=args.iterations, device=args.device)

    print("--- 2. Exporting and Profiling ONNX Edge Model ---")
    onnx_path = optimizer.export_onnx(imgsz=640)
    onnx_stats = optimizer.benchmark_latency(onnx_path, iterations=args.iterations, device=args.device)

    # Save summary
    results = {
        "device": args.device,
        "pytorch_fp32": pt_stats,
        "onnx_edge": onnx_stats
    }

    out_file = Path("benchmark_results.json")
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print("\n================== BENCHMARK SUMMARY ==================")
    print(f"Device: {args.device.upper()}")
    print(f"{'Metric':<25} | {'PyTorch FP32':<15} | {'ONNX Edge':<15}")
    print("-" * 60)
    print(f"{'FPS':<25} | {pt_stats['fps']:<15} | {onnx_stats['fps']:<15}")
    print(f"{'Avg Latency (ms)':<25} | {pt_stats['avg_latency_ms']:<15} | {onnx_stats['avg_latency_ms']:<15}")
    print(f"{'Median Latency (ms)':<25} | {pt_stats['median_latency_ms']:<15} | {onnx_stats['median_latency_ms']:<15}")
    print(f"{'P95 Latency (ms)':<25} | {pt_stats['p95_latency_ms']:<15} | {onnx_stats['p95_latency_ms']:<15}")
    print(f"{'Model Size (MB)':<25} | {pt_stats['file_size_mb']:<15} | {onnx_stats['file_size_mb']:<15}")
    print("=======================================================\n")
    print(f"[Done] Saved benchmark results to {out_file}")


if __name__ == "__main__":
    main()
