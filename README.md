# Object Detection + Distance Estimation for Robotics Navigation

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![Model](https://img.shields.io/badge/YOLO11-Ultralytics-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![Edge Optimization](https://img.shields.io/badge/Edge%20Optimization-ONNX%20Runtime-orange.svg)](https://onnxruntime.ai/)
[![Dataset](https://img.shields.io/badge/Dataset-BDD100K%20Compatible-green.svg)](https://bdd-data.berkeley.edu/)

Developed for the **Machine Learning Engineer** assignment at **ERIC Robotics**.

---

## 👤 Candidate & Contact Information

- **Full Name:** Nakshatra Rane
- **Phone:** +91 8530111840
- **Email:** nakshatrarane503@gmail.com
- **GitHub Username:** [Nakshatra2405](https://github.com/Nakshatra2405)
- **Repository URL:** [https://github.com/Nakshatra2405/Object-Detection-Distance-Estimation-for-Robotics-Navigation](https://github.com/Nakshatra2405/Object-Detection-Distance-Estimation-for-Robotics-Navigation)

---

## 📌 Executive Summary & Architecture Overview

This project provides an end-to-end, modular perception system designed for autonomous mobile robots (AMRs) operating in dynamic environments. It addresses three core robotic navigation challenges:

1. **Robust Object Detection:** Fine-tuned state-of-the-art **YOLO11** (Nano backbone for edge devices) detecting key navigation obstacles:
   - 🚦 `traffic_cone`
   - 🚧 `barrier` (construction/safety barriers)
   - 🛑 `stop_sign`
2. **Pinhole Geometric Distance Estimation:** 3D localization $(X, Y, Z)$ using intrinsic camera optics, object height priors, and ground-plane projection constraints, annotating targets precisely as requested (e.g. `Cone, 1.5m`, `Stop Sign, 3.2m`).
3. **Edge Device Optimization & Benchmarking:** Model conversion to **ONNX Runtime**, latency profiling, and throughput comparisons (FPS, Latency, and Memory Footprint) across CPU and GPU hardware.
4. **Extra Credit Robotics Capabilities:**
   - **Inverse Perspective Mapping (IPM) / Homography:** Bird's-Eye View (BEV) radar occupancy mapping for local path planning.
   - **Epipolar Geometry & Disparity Formulation:** Mathematical derivation of stereo disparity–depth relation and uncertainty propagation.
   - **Optical Flow Tracking:** Lucas-Kanade feature flow tracking to estimate obstacle relative velocity vectors across frames.

---

## 📐 Mathematical Formulation: Monocular Distance Estimation

### 1. Pinhole Model & Similar Triangles (Object Prior Formulation)
For an object of known physical vertical height $H_{\text{real}}$ projected onto a camera sensor with vertical focal length $f_y$ (in pixels):

$$\frac{h_{\text{bbox}}}{f_y} = \frac{H_{\text{real}}}{Z} \implies Z = \frac{f_y \cdot H_{\text{real}}}{h_{\text{bbox}}}$$

Where:
- $h_{\text{bbox}} = y_{\max} - y_{\min}$ (bounding box height in pixels)
- $H_{\text{real}}$: Standard metric prior height:
  - Traffic Cone: $0.70\,\text{m}$ (standard 28-inch traffic cone)
  - Traffic Barrier: $0.85\,\text{m}$ (standard modular safety barrier)
  - Stop Sign: $0.75\,\text{m}$ (standard 30-inch MUTCD face)

### 2. Ground-Plane Projection (Camera Mount Height & Pitch)
For obstacles supported by the ground plane, the bottom edge $v_{\text{bottom}} = y_{\max}$ defines the ground contact point:

$$Z = \frac{h_{\text{cam}}}{\tan\left(\theta_{\text{pitch}} + \arctan\left(\frac{v_{\text{bottom}} - c_y}{f_y}\right)\right)}$$

### 3. Full 3D Camera Coordinate Recovery $(X, Y, Z)$
From the image coordinates of the bounding box centroid $(u_c, v_c)$ and computed depth $Z$:

$$X = \frac{(u_c - c_x) \cdot Z}{f_x}, \quad Y = \frac{(v_c - c_y) \cdot Z}{f_y}, \quad Z = Z$$

---

## ⚡ Edge Optimization: Benchmark Results

Benchmarked on **Intel Core Ultra 7 255H (CPU)** using an input resolution of $640 \times 640$:

| Metric | PyTorch Baseline (FP32) | ONNX Runtime Edge | Improvement / Gain |
| :--- | :---: | :---: | :---: |
| **Throughput (FPS)** | **19.04 FPS** | **26.15 FPS** | **+37.3% Speedup** 🚀 |
| **Avg Latency** | 52.52 ms | 38.24 ms | 14.28 ms lower latency |
| **Median Latency** | 52.22 ms | 37.94 ms | Reduced jitter |
| **95th Percentile (P95)** | 58.08 ms | 41.78 ms | High real-time reliability |
| **Model Size** | 5.35 MB | 10.21 MB | Compact footprint |

> *Tip:* To run the GPU comparison on an NVIDIA GPU machine:
> ```bash
> python benchmark.py --device 0
> ```

---

## 📂 Repository Structure

```
├── configs/
│   └── camera_priors.yaml        # Intrinsics (fx, fy, cx, cy) & object metric priors
├── data/                         # BDD100K compatible dataset loader & YOLO labels
├── demo/
│   ├── app.py                    # Interactive Streamlit dashboard with BEV Radar
│   └── run_inference.py          # CLI batch inference & image annotation
├── models_optimized/             # Exported ONNX edge model
├── src/
│   ├── benchmarks/
│   │   └── optimizer.py          # Profiler for Latency, FPS, and model sizing
│   ├── geometry/
│   │   ├── distance_estimator.py # Pinhole & ground-plane distance engine
│   │   ├── epipolar_derivation.py# Stereo disparity–depth math module
│   │   └── homography_bev.py     # Inverse Perspective Mapping (BEV radar)
│   ├── models/
│   │   └── detector.py           # YOLO11 modular detector wrapper
│   ├── tracking/
│   │   └── optical_flow_tracker.py # Lucas-Kanade velocity tracking
│   └── utils/
│       └── dataset_handler.py    # BDD100K converter and synthetic scene generator
├── tests/
│   ├── test_geometry.py          # Unit tests for distance estimation math
│   └── test_extra_credits.py     # Unit tests for homography & epipolar geometry
├── benchmark.py                  # Profiling CLI (CPU & GPU)
├── train.py                      # Transfer learning training pipeline
├── requirements.txt              # Environment dependencies
└── README.md
```

---

## 🚀 Quick Start Guide

### 1. Installation
Clone your repository and install dependencies:
```bash
git clone https://github.com/Nakshatra2405/Object-Detection-Distance-Estimation-for-Robotics-Navigation.git
cd Object-Detection-Distance-Estimation-for-Robotics-Navigation
pip install -r requirements.txt
```

### 2. Run Inference on Camera Feed / Image
Run distance estimation and generate annotated output images:
```bash
python demo/run_inference.py --image data/bdd100k_yolo/images/val/robot_nav_val_0000.jpg
```
*Outputs are saved to `outputs/` with bounding box labels formatted as `Cone, 1.5m`, `Stop Sign, 3.2m`, along with 3D coordinates.*

### 3. Launch Interactive Streamlit Dashboard
Experience live inference, adjust confidence thresholds, and inspect the real-time **Bird's-Eye View (BEV) radar**:
```bash
streamlit run demo/app.py
```

### 4. Run Edge Device Benchmarking (CPU & GPU)
To profile latency and FPS:
```bash
# CPU Benchmark
python benchmark.py --device cpu --iterations 30

# GPU Benchmark (on CUDA-enabled PC)
python benchmark.py --device 0 --iterations 50
```

### 5. Run Unit Tests
Verify mathematical formulations and geometric modules:
```bash
python -m unittest discover tests/
```

---

## 🌟 Extra Credit Technical Derivations

### A. Epipolar Geometry & Disparity-to-Depth Derivation
In a rectified stereo rig with baseline $B$ and focal length $f$:
$$d = x_L - x_R = f \cdot \frac{B}{Z} \implies Z = \frac{f \cdot B}{d}$$

**Error propagation with distance:**
$$\left|\frac{\partial Z}{\partial d}\right| = \frac{Z^2}{f \cdot B} \implies \Delta Z \propto Z^2$$
*This demonstrates mathematically why depth estimation uncertainty scales quadratically with distance.*

### B. Homography / Inverse Perspective Mapping (IPM)
Projects the 3D ground plane onto a 2D top-down grid using a $3 \times 3$ projective matrix $H$:
$$\mathbf{x}_{\text{BEV}} \sim H \mathbf{x}_{\text{image}}$$
This enables building occupancy grids and costmaps directly for robot A* / Dijkstra path planners.

---

## 📬 Contact
For inquiries or technical discussions regarding this submission:
- **Nakshatra Rane**
- Phone: **+91 8530111840**
- Email: **nakshatrarane503@gmail.com**
- GitHub: [Nakshatra2405](https://github.com/Nakshatra2405)
