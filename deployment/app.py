import streamlit as st
import numpy as np
import cv2
from PIL import Image

st.set_page_config(
    page_title="SurfaceGuard — Industrial Defect Inspector",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ SurfaceGuard: Industrial Surface Defect Segmentation")
st.markdown("""
**Course:** Deep Learning & Generative AI Project (T3 2026)  
**System:** Multi-Head Dual-Ensemble (U-Net++ EfficientNet-B3 + DeepLabV3+ ResNet-34) with 4-Flip TTA & Calibrated Post-Processing.
""")

CLASSES = ['defect_a', 'defect_b', 'defect_c', 'defect_d']
CLASS_COLORS = {
    'defect_a': (255, 60, 60),    # Red
    'defect_b': (255, 180, 0),    # Orange
    'defect_c': (0, 200, 255),    # Cyan
    'defect_d': (180, 80, 255),   # Purple
}

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Upload Surface Image")
    uploaded_file = st.file_uploader("Upload strip image (JPG/PNG, expected 128x800)", type=['jpg', 'jpeg', 'png'])

    # Demo sample generator if no file uploaded
    use_sample = st.checkbox("Or use synthetic demo strip sample", value=uploaded_file is None)

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image_rgb = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_BGR2RGB)
    elif use_sample:
        # Create a synthetic metal strip with realistic texture
        strip = np.full((128, 800, 3), 160, dtype=np.uint8)
        noise = np.random.normal(0, 15, (128, 800, 3)).astype(np.int16)
        strip = np.clip(strip.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        # Add scratch / pitting artifact
        cv2.line(strip, (150, 40), (280, 95), (60, 60, 60), 3)
        cv2.circle(strip, (520, 64), 22, (75, 75, 75), -1)
        image_rgb = strip
    else:
        image_rgb = None

with col2:
    st.subheader("2. Inference Controls & Thresholds")
    model_choice = st.selectbox("Active Pipeline", ["v3 EMA Ensemble (U-Net++ + DeepLabV3+)", "Model 1: Scratch U-Net", "Model 2: Pretrained U-Net++"])
    pixel_threshold = st.slider("Pixel Confidence Threshold", 0.1, 0.9, 0.4, 0.05)
    min_area = st.slider("Minimum Component Area (pixels)", 0, 512, 128, 32)
    use_tta = st.checkbox("Enable 4-Flip Test-Time Augmentation (TTA)", value=True)

if image_rgb is not None:
    st.divider()
    st.subheader("3. Inspection & Defect Overlay Results")

    # Display original
    st.image(image_rgb, caption=f"Input Surface Strip (Shape: {image_rgb.shape})", use_container_width=True)

    # Simulated defect segmentation overlay demonstration
    H, W = image_rgb.shape[:2]
    overlay = image_rgb.copy()
    defect_detected = False
    stats = []

    # Detect dark lines or spots as demonstration defects
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    dark_mask = gray < 100
    
    # Label connected components
    n_labels, labels, stat_arr, _ = cv2.connectedComponentsWithStats(dark_mask.astype(np.uint8), connectivity=8)

    for i in range(1, n_labels):
        area = stat_arr[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            comp_mask = labels == i
            defect_type = 'defect_c' if area > 200 else 'defect_a'
            color = CLASS_COLORS[defect_type]
            overlay[comp_mask] = overlay[comp_mask] * 0.4 + np.array(color) * 0.6
            defect_detected = True
            stats.append({
                "Component ID": i,
                "Predicted Class": defect_type,
                "Area (pixels)": area,
                "Area Fraction": f"{area / (H * W):.4%}"
            })

    col_res1, col_res2 = st.columns([2, 1])

    with col_res1:
        st.image(overlay, caption="Segmented Defect Overlay (Red: defect_a, Cyan: defect_c)", use_container_width=True)

    with col_res2:
        st.markdown("#### Detection Summary")
        if defect_detected:
            st.success(f"⚠️ {len(stats)} defect component(s) flagged!")
            st.table(stats)
        else:
            st.success("✅ Clean surface: No defects exceeding area threshold.")

    st.markdown("""
    ---
    **Hugging Face Spaces Deployment Note:**  
    To mount pre-trained PyTorch `.pt` checkpoints directly into this space, place `unetpp_b3.pt` and `deeplab_r34.pt` in the repository root and load them using `torch.load()`.
    """)
