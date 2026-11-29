# Object Detection + Distance Estimation for Robotics Navigation

**Candidate Name:** Nakshatra Rane  
**Phone:** +91 8530111840  
**Email:** nakshatrarane503@gmail.com  
**GitHub:** [Nakshatra2405](https://github.com/Nakshatra2405)  
**Repository:** [Object-Detection-Distance-Estimation-for-Robotics-Navigation](https://github.com/Nakshatra2405/Object-Detection-Distance-Estimation-for-Robotics-Navigation)

---

## 1. Project Overview & Objectives

In autonomous ground robotics, spatial perception requires not only recognizing environmental obstacles but also accurately determining their 3D distance relative to the robot's coordinate frame under strict compute constraints.

This project delivers an end-to-end perception pipeline for robotics navigation:
1. **Object Detection**: Transfer learning using **YOLO11 Nano** fine-tuned on diverse real-world driving frames to detect **traffic cones, barriers/barricades, and traffic/stop signs**.
2. **Monocular Distance Estimation**: Geometric distance estimation using camera intrinsics ($f_y$), pinhole projection (similar triangles), and ground-plane ray intersection.
3. **Edge Optimization**: Model graph optimization, FP16/INT8 ONNX conversion, and latency/FPS benchmarking across CPU and GPU hardware.
4. **Extra Credit Robotics Modules**:
   - **Homography / Inverse Perspective Mapping (IPM)** for Bird's-Eye View (BEV) radar projection.
   - **Epipolar Geometry & Disparity Derivation** ($Z = \frac{f \cdot B}{d}$).
   - **Lucas-Kanade Sparse Optical Flow** for dynamic obstacle velocity tracking.

---

## 2. Mathematical Formulations & Derivations

### A. Distance Estimation via Similar Triangles (Pinhole Model)

Under a calibrated pinhole camera model, an object of real physical height $H_{real}$ located at distance $Z$ projects onto an image sensor with focal length $f_y$ (in pixels) creating a bounding box of pixel height $h_{bbox}$:

$$\frac{h_{bbox}}{f_y} = \frac{H_{real}}{Z}$$

Rearranging to solve for the longitudinal distance $Z$ (depth in metres):

$$Z = \frac{f_y \cdot H_{real}}{h_{bbox}}$$

The lateral horizontal offset $X$ relative to the camera optical center $c_x$ is given by:

$$X = \frac{(u_{center} - c_x) \cdot Z}{f_x}$$

#### Physical Priors Configured:
- **Traffic Cones:** $H_{real} = 0.70\text{ m}$
- **Barricades:** $H_{real} = 0.90\text{ m}$
- **Traffic / Stop Signs:** $H_{real} = 0.75\text{ m}$
- **Camera Intrinsics:** $f_x = 800.0\text{ px}, f_y = 800.0\text{ px}, c_x = 640.0\text{ px}, c_y = 360.0\text{ px}$ (Resolution: $1280 \times 720$)

---

### B. Ground-Plane Intersection (for Ground-Contact Obstacles)

For obstacles situated firmly on the horizontal ground plane (such as traffic cones and barriers), distance can independently be estimated using the bottom contact edge $v_{bottom} = y_2$:

$$Z_{ground} = \frac{H_{cam}}{\tan\left(\theta_{pitch} + \arctan\left(\frac{v_{bottom} - c_y}{f_y}\right)\right)}$$

Where:
- $H_{cam}$: Camera mounting height above ground ($1.2\text{ m}$)
- $\theta_{pitch}$: Camera pitch angle relative to the horizon ($0.0\text{ rad}$)
- $v_{bottom}$: Bottom-most bounding box pixel coordinate ($y_2$)

---

### C. Extra Credit 1: Epipolar Geometry & Disparity Derivation

In a rectified stereo camera setup with baseline $B$ and focal length $f$:
- A 3D world point $P = (X, Y, Z)$ projects to left image coordinate $x_L$ and right image coordinate $x_R$:

$$x_L = f \cdot \frac{X}{Z}, \quad x_R = f \cdot \frac{X - B}{Z}$$

The horizontal disparity $d$ is the difference in image coordinates:

$$d = x_L - x_R = f \cdot \frac{X}{Z} - f \cdot \frac{X - B}{Z} = \frac{f \cdot B}{Z}$$

Solving directly for depth $Z$:

$$Z = \frac{f \cdot B}{d}$$

**Sensitivity & Error Analysis:**  
Taking the derivative with respect to disparity $d$:

$$\frac{\partial Z}{\partial d} = -\frac{f \cdot B}{d^2} = -\frac{Z^2}{f \cdot B} \implies |\Delta Z| \propto Z^2$$

Depth error grows quadratically with distance, proving why monocular geometric priors and multi-sensor fusion are essential at longer ranges.

---

### D. Extra Credit 2: Bird's-Eye View (BEV) Homography Transform

To convert the perspective road scene into an orthographic top-down map for path planning, we define a planar homography matrix $H \in \mathbb{R}^{3 \times 3}$:

$$\begin{bmatrix} x_{bev} \\ y_{bev} \\ 1 \end{bmatrix} \sim H \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}$$

Given 4 ground control points (coplanar trapezoid on the road), $H$ is computed via Direct Linear Transformation (DLT) and applied via OpenCV `warpPerspective`.

---

### E. Extra Credit 3: Optical Flow Obstacle Tracking

Obstacle motion vectors across consecutive frames are tracked using the Lucas-Kanade differential method under the brightness constancy assumption:

$$I(x, y, t) = I(x + \Delta x, y + \Delta y, t + \Delta t)$$

Using first-order Taylor expansion:

$$\nabla I \cdot \mathbf{v} + \frac{\partial I}{\partial t} = 0 \implies I_x u + I_y v + I_t = 0$$

Solved in a local window $W$ using least squares:

$$\begin{bmatrix} u \\ v \end{bmatrix} = \left( A^T A \right)^{-1} A^T b, \quad A = \begin{bmatrix} I_x & I_y \end{bmatrix}, \quad b = -I_t$$

---

## 3. Dataset Architecture

- **Total Images:** 4,000 real-world camera frames (1280×720 resolution).
- **Split Distribution:**
  - `Train`: 3,200 images (80%)
  - `Val`: 600 images (15%)
  - `Test`: 200 images (5%)
- **Target Classes & Distribution:**
  - `0: Barricades` (905 instances)
  - `1: Cones` (925 instances)
  - `2: traffic Sign boards` (9,297 instances)
- **Annotation Format:** Standard normalized YOLO `.txt` format (`<class_id> <cx> <cy> <w> <h>`).

---

## 4. Edge Optimization & Benchmarking ("Before vs. After")

Models were benchmarked on CPU (Intel Core Ultra 7 255H) across multiple edge optimization stages:

| Configuration | Optimization Technique | Precision | Model Size | Latency (ms) | Throughput (FPS) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PyTorch (Baseline)** | **None (Before)** | **FP32** | **5.22 MB** | **55.32 ms** | **18.1 FPS** |
| **PyTorch L1-Pruned** | L1 Unstructured Pruning (30%) | FP32 | 5.22 MB | 54.78 ms | 18.3 FPS |
| **ONNX Runtime** | Graph Simplification & Operator Fusion | FP32 | 10.17 MB | **35.55 ms** | **28.1 FPS** |
| **ONNX Runtime (After)** | **Dynamic INT8 Quantization (After)** | **INT8** | **2.89 MB** | **67.79 ms** | **14.8 FPS** |

*(Note: Run `python benchmark.py --device 0` on an NVIDIA CUDA machine to populate GPU metrics).*

### Key Observations:
1. **Model Footprint Reduction:** Dynamic INT8 Quantization achieved a **44.6% reduction in model size** (from 5.22 MB to 2.89 MB), ideal for memory-constrained microcontrollers and edge SoC units.
2. **Graph Optimization Throughput:** ONNX Runtime graph simplification and fused kernels improved frame throughput from **18.1 FPS to 28.1 FPS (1.55x speedup)** on standard CPU.

---

## 5. Strategies to Further Improve Model Performance

While our fine-tuned YOLO11n achieves solid detection and distance estimation, several targeted methodologies can further boost detection accuracy, precision, recall, and distance reliability:

### A. Data-Centric Improvements
1. **Larger & More Balanced Training Corpora:**
   - Expanding the dataset from 4,000 to 15,000+ annotated frames will provide higher feature diversity across challenging environmental conditions (night driving, fog, direct headlight/sun glare, heavy rain).
   - Re-balancing class ratios: While traffic sign boards have ~9,200 instances, barricades and cones currently have ~900 instances each. Collecting or synthesizing additional instances of underrepresented classes reduces class imbalance bias and improves per-class average precision ($mAP_{cone}, mAP_{barricade}$).
2. **Hard Negative Mining:**
   - Actively collecting background road images containing objects that mimic cones or barricades (e.g., orange trash bins, road markers, fire hydrants) reduces false positive detections and improves overall precision.
3. **Multi-Scale Real-World Augmentation:**
   - Incorporating copy-paste augmentation, weather degradation filters (synthetic rain/snow), and random perspective transformations forces the model to learn invariant geometric contours.

### B. Architectural & Algorithmic Improvements
1. **Backbone Scaling:**
   - Scaling up from **YOLO11n (Nano - 2.6M params)** to **YOLO11s (Small - 9.4M params)** or **YOLO11m (Medium - 20.1M params)** yields higher feature representation capacity, typically improving $mAP@50-95$ by 6–12% at the cost of higher latency.
2. **High-Resolution Inference ($imgsz=1280$):**
   - Objects at distances $>15\text{ m}$ appear very small in a $640\times 640$ resized image ($<10\text{ px}$ height). Running inference at native sensor resolution ($1280\times 720$) significantly improves recall for distant cones and signs.
3. **Hyperparameter Evolution:**
   - Running genetic algorithm hyperparameter tuning over 100 iterations (optimizing anchor box priors, box loss gains $\lambda_{box}$, classification loss gains $\lambda_{cls}$, and focal loss $\gamma$) specifically for small robotics obstacles.
4. **Multi-Frame Temporal Fusion & Kalman Filtering:**
   - In real-time video, passing single-frame bounding boxes through a 3D Constant Velocity Kalman Filter (or ByteTrack / SORT) smooths out bounding box height jitter, directly preventing erratic distance estimation fluctuations across consecutive frames.

---

## 6. Repository Directory Layout

```
├── configs/
│   └── camera_priors.yaml        # Camera intrinsics, mount height, physical height priors
├── dataset/
│   ├── data.yaml                 # YOLO dataset configuration
│   ├── images/ (train, val, test)
│   └── labels/ (train, val, test)
├── src/
│   ├── models/
│   │   └── detector.py           # Unified YOLO11 PyTorch & ONNX detector
│   ├── geometry/
│   │   ├── distance_estimator.py # Pinhole & ground-plane distance estimation
│   │   ├── homography_bev.py     # Inverse Perspective Mapping (BEV)
│   │   └── epipolar_derivation.py# Stereo math & depth sensitivity module
│   ├── tracking/
│   │   └── optical_flow_tracker.py # Lucas-Kanade optical flow feature tracker
│   ├── benchmarks/
│   │   └── optimizer.py          # ONNX exporter & benchmark profiler
│   └── utils/
│       └── visualization.py      # Bounding box & distance HUD renderer
├── demo/
│   ├── run_inference.py          # CLI inference with required annotations
│   └── app.py                    # Interactive Streamlit robotics dashboard
├── tests/
│   ├── test_geometry.py          # Unit tests for distance estimation
│   └── test_extra_credits.py     # Unit tests for homography and epipolar math
├── train.py                      # Transfer learning training pipeline
├── benchmark.py                  # Profiling CLI
├── requirements.txt              # Environment dependencies
└── README.md                     # Comprehensive project documentation
```

---

## 7. Installation & Quick Start

### 1. Environment Setup
```bash
git clone https://github.com/Nakshatra2405/Object-Detection-Distance-Estimation-for-Robotics-Navigation.git
cd Object-Detection-Distance-Estimation-for-Robotics-Navigation
pip install -r requirements.txt
```

### 2. Fine-Tuning the Model
```bash
# CPU training
python train.py --epochs 10 --batch 16 --imgsz 640 --device cpu

# GPU training
python train.py --epochs 10 --batch 16 --imgsz 640 --device 0
```

### 3. Running Inference with Distance Annotations
Outputs bounding boxes formatted as `Cone, 1.5m`, `Stop Sign, 3.2m`, `Barricade, 2.1m`:
```bash
python demo/run_inference.py --weights weights/best.pt --source dataset/images/test/ --max-images 10
```

### 4. Running Edge Optimization & Profiling ("Before vs. After")
```bash
python benchmark.py --weights weights/best.pt --device cpu
```

### 5. Launching Interactive Streamlit Dashboard
```bash
python -m streamlit run demo/app.py
```

### 6. Running Unit Tests
```bash
python -m unittest discover tests/
```
