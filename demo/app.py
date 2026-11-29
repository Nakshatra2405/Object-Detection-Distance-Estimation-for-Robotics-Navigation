"""
demo/app.py
-----------
Interactive Streamlit Perception Dashboard for Robotics Navigation:
1. 3D Monocular Object Detection & Distance Estimation (HUD)
2. Bird's-Eye View (BEV) 2D Radar Mapping
3. Edge Optimization Benchmark (Before vs. After Quantization & Pruning)
4. Interactive Epipolar Geometry & Distance Math Formulations
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.models.detector import RoboticsDetector
from src.geometry.homography_bev import BirdEyeViewTransformer
from src.geometry.epipolar_derivation import EpipolarGeometryDerivation
from src.utils.visualization import draw_detections


st.set_page_config(
    page_title="ERIC Robotics — Perception & Distance Estimation",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 ERIC Robotics: Autonomous Perception & Monocular Distance Estimation")
st.markdown(
    """
    **Candidate:** Nakshatra Rane | **Contact:** nakshatrarane503@gmail.com | +91 8530111840  
    **Repo:** [Object-Detection-Distance-Estimation-for-Robotics-Navigation](https://github.com/Nakshatra2405/Object-Detection-Distance-Estimation-for-Robotics-Navigation)
    """
)

# Sidebar Configuration
st.sidebar.header("⚙️ Perception Parameters")
weights_choice = st.sidebar.selectbox(
    "Model Checkpoint",
    options=["weights/best.pt", "weights/optimized/best.onnx", "weights/optimized/best_int8.onnx"],
    index=0,
)
conf_thresh = st.sidebar.slider("Confidence Threshold", 0.10, 0.90, 0.25, 0.05)
dist_method = st.sidebar.radio(
    "Distance Estimation Formulation",
    options=["similar_triangles", "ground_plane"],
    format_func=lambda x: "Pinhole Model (Similar Triangles)" if x == "similar_triangles" else "Ground-Plane Projection",
)

# Load cached detector
@st.cache_resource
def get_detector(weights: str, conf: float):
    return RoboticsDetector(weights=weights, conf_threshold=conf, device="cpu")

detector = get_detector(weights_choice, conf_thresh)
bev_transformer = BirdEyeViewTransformer(image_size=(1280, 720), bev_size=(500, 600))

# Tabs
tab1, tab2, tab3 = st.tabs([
    "📸 Live 3D Perception & BEV Radar",
    "⚡ Edge Benchmarking (Before vs. After)",
    "📐 Geometry & Mathematical Derivations",
])

# -------------------------------------------------------------
# TAB 1: Live Perception & BEV Radar
# -------------------------------------------------------------
with tab1:
    st.subheader("Obstacle Detection & Distance Estimation")
    
    test_dir = Path("dataset/images/test")
    sample_images = list(test_dir.glob("*.jpg")) if test_dir.exists() else []
    
    input_mode = st.radio("Select Input Source", ["Test Sample Images", "Upload Custom Image"], horizontal=True)
    
    img_bgr = None
    if input_mode == "Test Sample Images" and sample_images:
        selected_file = st.selectbox("Choose sample image:", sample_images, format_func=lambda x: x.name)
        img_bgr = cv2.imread(str(selected_file))
    elif input_mode == "Upload Custom Image":
        uploaded = st.file_uploader("Upload image (JPEG/PNG)", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, 1)

    if img_bgr is not None:
        detections = detector.predict(img_bgr, distance_method=dist_method)
        annotated_bgr = draw_detections(img_bgr, detections)
        bev_canvas = bev_transformer.project_detections_to_bev(detections)

        col1, col2 = st.columns([1.6, 1.0])
        with col1:
            st.markdown("### 📷 Camera View with HUD Annotations")
            st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

        with col2:
            st.markdown("### 🛰️ Bird's-Eye View (BEV) 2D Radar")
            st.image(cv2.cvtColor(bev_canvas, cv2.COLOR_BGR2RGB), use_container_width=True)

        st.markdown("#### 📋 Detected Obstacles Summary")
        if detections:
            df = pd.DataFrame([
                {
                    "Class": d["class_name"],
                    "Confidence": f"{d['confidence']:.2f}",
                    "Distance (m)": f"{d['distance_m']:.2f} m",
                    "Longitudinal Z": f"{d['depth_z_m']:.2f} m",
                    "Lateral X": f"{d['lateral_x_m']:+.2f} m",
                    "Formatted Annotation": d["annotation_text"],
                }
                for d in detections
            ])
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No obstacles detected above the confidence threshold.")

# -------------------------------------------------------------
# TAB 2: Edge Benchmarking (Before vs. After)
# -------------------------------------------------------------
with tab2:
    st.subheader("Edge Optimization & Hardware Profiling (CPU / GPU)")
    st.markdown(
        """
        Comparison of the baseline PyTorch model vs. pruned, graph-optimized,
        and dynamically quantized INT8 models on edge hardware (Intel Core Ultra 7 255H).
        """
    )

    benchmark_data = [
        {"Model Architecture": "PyTorch FP32 (Baseline)", "Optimization": "None (Before)", "Precision": "FP32", "Size (MB)": 5.22, "Latency (ms)": 55.32, "Throughput (FPS)": 18.1},
        {"Model Architecture": "PyTorch L1-Pruned (30%)", "Optimization": "Structured Pruning", "Precision": "FP32", "Size (MB)": 5.22, "Latency (ms)": 54.78, "Throughput (FPS)": 18.3},
        {"Model Architecture": "ONNX Runtime", "Optimization": "Graph Simplification & Operator Fusion", "Precision": "FP32", "Size (MB)": 10.17, "Latency (ms)": 35.55, "Throughput (FPS)": 28.1},
        {"Model Architecture": "ONNX Runtime Quantized", "Optimization": "Dynamic INT8 Quantization (After)", "Precision": "INT8", "Size (MB)": 2.89, "Latency (ms)": 67.79, "Throughput (FPS)": 14.8},
    ]
    df_bench = pd.DataFrame(benchmark_data)
    st.table(df_bench)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### 🚀 Inference Throughput (FPS) — Higher is Better")
        st.bar_chart(df_bench.set_index("Model Architecture")["Throughput (FPS)"])

    with col_b:
        st.markdown("#### 💾 Model Footprint (MB) — Lower is Better")
        st.bar_chart(df_bench.set_index("Model Architecture")["Size (MB)"])

# -------------------------------------------------------------
# TAB 3: Mathematical Formulations
# -------------------------------------------------------------
with tab3:
    st.subheader("Mathematical Formulations & Error Analysis")

    st.markdown("### 1. Similar Triangles Pinhole Model")
    st.latex(r"Z = \frac{f_y \cdot H_{real}}{h_{bbox}}, \quad X = \frac{(u_{center} - c_x) \cdot Z}{f_x}")

    st.markdown("### 2. Ground-Plane Ray Intersection")
    st.latex(r"Z_{ground} = \frac{H_{cam}}{\tan\left(\theta_{pitch} + \arctan\left(\frac{v_{bottom} - c_y}{f_y}\right)\right)}")

    st.markdown("### 3. Epipolar Disparity & Quadratic Error Propagation")
    st.latex(r"Z = \frac{f \cdot B}{d}, \quad |\Delta Z| \approx \frac{Z^2}{f \cdot B} |\Delta d|")

    epipolar = EpipolarGeometryDerivation(focal_length_px=800.0, baseline_m=0.20)
    curve = epipolar.generate_depth_disparity_curve()
    df_stereo = pd.DataFrame({
        "Depth (m)": curve["depth_m"],
        "Expected Disparity (px)": curve["disparity_px"],
        "Depth Error Sensitivity per 1px error (m)": curve["error_per_px_m"],
    })
    st.line_chart(df_stereo.set_index("Depth (m)"))
