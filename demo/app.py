"""
Interactive Streamlit Dashboard for Robotics Navigation:
- Live/Static image inference with YOLO11
- Real-time distance estimation & 3D coordinate mapping
- Bird's-Eye View (BEV) Obstacle Radar Map
- Edge Device Benchmark Viewer (CPU & GPU)
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import streamlit as st
import cv2
import numpy as np
import yaml
from PIL import Image

from src.models.detector import RoboticsDetector
from src.geometry.distance_estimator import DistanceEstimator
from src.geometry.homography_bev import HomographyBEV


st.set_page_config(
    page_title="ERIC Robotics - Navigation Obstacle & Distance Estimation",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Autonomous Robotics: Detection & Distance Estimation")
st.markdown("**Candidate:** Nakshatra Rane | **Target Classes:** Traffic Cone, Barrier, Stop Sign")

# Sidebar
st.sidebar.header("⚙️ Configuration")
conf_thresh = st.sidebar.slider("Detection Confidence", 0.1, 1.0, 0.25, 0.05)
model_choice = st.sidebar.selectbox("Model Backbone", ["YOLO11 Nano (yolo11n.pt)", "ONNX Edge (models_optimized/yolo11_edge.onnx)"])
model_path = "yolo11n.pt" if "yolo11n.pt" in model_choice else "models_optimized/yolo11_edge.onnx"

with open("configs/camera_priors.yaml", "r") as f:
    config = yaml.safe_load(f)

estimator = DistanceEstimator(config)
bev = HomographyBEV()

tab1, tab2, tab3 = st.tabs(["🎯 Live Inference & BEV Radar", "📊 Edge Benchmarks (CPU & GPU)", "📐 Geometric Derivations"])

with tab1:
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Camera View")
        sample_images = list(Path("data/bdd100k_yolo/images/val").glob("*.jpg"))
        selected_img = st.selectbox("Select Test Image", [str(p) for p in sample_images])
        
        if selected_img:
            img_bgr = cv2.imread(selected_img)
            detector = RoboticsDetector(model_path=model_path, conf_threshold=conf_thresh)
            detections = detector.predict(img_bgr)

            bev_radar = np.zeros((600, 600, 3), dtype=np.uint8)
            # Draw robot base at bottom center
            cv2.circle(bev_radar, (300, 580), 12, (0, 255, 0), -1)
            cv2.putText(bev_radar, "ROBOT", (275, 595), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

            # Draw concentric distance rings (2m, 4m, 6m, 8m)
            for d in [2, 4, 6, 8]:
                r = int(d * 60)
                cv2.circle(bev_radar, (300, 580), r, (60, 60, 60), 1)
                cv2.putText(bev_radar, f"{d}m", (305, 580 - r), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)

            for det in detections:
                cls_name = det["class_name"]
                bbox = det["bbox"]
                conf = det["confidence"]
                est = estimator.estimate(cls_name, bbox)
                
                # Annotate image
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 140, 255), 2)
                label = f"{est['annotation']} ({conf:.2f})"
                cv2.putText(img_bgr, label, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

                # Project to BEV radar
                x_3d, _, z_3d = est["coords_3d"]
                radar_px = int(300 + (x_3d * 60))
                radar_py = int(580 - (z_3d * 60))
                if 0 <= radar_px < 600 and 0 <= radar_py < 600:
                    cv2.circle(bev_radar, (radar_px, radar_py), 8, (0, 0, 255), -1)
                    cv2.putText(bev_radar, f"{cls_name[:4]}:{z_3d:.1f}m", (radar_px + 10, radar_py), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

            st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    with col2:
        st.subheader("Bird's-Eye-View (BEV) Top-Down Radar")
        st.image(cv2.cvtColor(bev_radar, cv2.COLOR_BGR2RGB), caption="Top-Down Obstacle Position Map (Robot at center bottom)", use_container_width=True)

with tab2:
    st.subheader("Edge Hardware Latency & Throughput Profile")
    if Path("benchmark_results.json").exists():
        with open("benchmark_results.json", "r") as f:
            bench = json.load(f)
        
        pt = bench.get("pytorch_fp32", {})
        edge = bench.get("onnx_edge", {})

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("PyTorch CPU FPS", f"{pt.get('fps', 0):.1f} FPS")
        m2.metric("ONNX Edge FPS", f"{edge.get('fps', 0):.1f} FPS", delta=f"{edge.get('fps', 0) - pt.get('fps', 0):.1f} FPS")
        m3.metric("PyTorch Latency", f"{pt.get('avg_latency_ms', 0):.1f} ms")
        m4.metric("ONNX Edge Latency", f"{edge.get('avg_latency_ms', 0):.1f} ms", delta=f"-{pt.get('avg_latency_ms', 0) - edge.get('avg_latency_ms', 0):.1f} ms")

        st.json(bench)
    else:
        st.info("Run `python benchmark.py` to populate edge benchmark numbers.")

with tab3:
    st.subheader("Mathematical Formulations & Robotics Geometry")
    st.markdown(r"""
    ### 1. Pinhole Model & Similar Triangles
    $$\frac{h_{\text{bbox}}}{f_y} = \frac{H_{\text{real}}}{Z} \implies Z = \frac{f_y \cdot H_{\text{real}}}{h_{\text{bbox}}}$$
    
    ### 2. Ground-Plane Constraint
    $$Z = \frac{h_{\text{cam}}}{\tan(\theta_{\text{pitch}} + \arctan((v_{\text{bottom}} - c_y) / f_y))}$$

    ### 3. Stereo Disparity-to-Depth
    $$Z = \frac{f \cdot B}{d}$$
    """)
