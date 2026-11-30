import os
import json
import cv2
import torch
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageFilter
from torchvision import models, transforms
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

st.set_page_config(page_title="FocusAudit | Shortcut & Saliency Auditor", layout="wide")

CLASS_NAMES = {0: "Landbird", 1: "Waterbird"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@st.cache_resource
def load_models():
    base_model = models.mobilenet_v3_small(weights=None)
    base_model.classifier[3] = torch.nn.Linear(base_model.classifier[3].in_features, 2)
    base_model.load_state_dict(torch.load("models/baseline_mobilenet.pth", map_location=DEVICE))
    base_model = base_model.to(DEVICE).eval()

    deb_model = models.mobilenet_v3_small(weights=None)
    deb_model.classifier[3] = torch.nn.Linear(deb_model.classifier[3].in_features, 2)
    deb_model.load_state_dict(torch.load("models/debiased_mobilenet.pth", map_location=DEVICE))
    deb_model = deb_model.to(DEVICE).eval()

    seg_model = models.segmentation.deeplabv3_mobilenet_v3_large(weights="DEFAULT").to(DEVICE).eval()
    return base_model, deb_model, seg_model


def get_bird_mask(seg_model, input_tensor):
    with torch.no_grad():
        logits = seg_model(input_tensor)["out"][0]
        probs = torch.softmax(logits, dim=0).cpu().numpy()
    # VOC class 3 = 'bird' (lower threshold taaki partial birds bhi detect hon)
    mask = (probs[3] > 0.15).astype(np.float32)

    # Fallback: agar bird bahut chhota/unusual ho toh center region mask use karo
    if mask.mean() < 0.03:
        h, w = mask.shape
        yy, xx = np.ogrid[:h, :w]
        center_dist = ((yy - h / 2) / (h * 0.32)) ** 2 + ((xx - w / 2) / (w * 0.32)) ** 2
        mask = (center_dist <= 1.0).astype(np.float32)
    return mask


def apply_counterfactual(pil_img, bird_mask, mode):
    resized = pil_img.resize((224, 224))
    if mode == "Original Image":
        return resized

    img_np = np.array(resized, dtype=np.float32)
    mask_3d = np.stack([bird_mask] * 3, axis=-1)

    if mode == "Counterfactual: Blur Background":
        blurred = np.array(resized.filter(ImageFilter.GaussianBlur(radius=14)), dtype=np.float32)
        out = img_np * mask_3d + blurred * (1.0 - mask_3d)
    else:  # Neutral Gray Background
        gray = np.full_like(img_np, 128.0)
        out = img_np * mask_3d + gray * (1.0 - mask_3d)

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def audit_single_model(model, input_tensor, rgb_float, bird_mask):
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        pred_idx = int(np.argmax(probs))
        conf = float(probs[pred_idx]) * 100

    cam = GradCAMPlusPlus(model=model, target_layers=[model.features[-1]])
    heatmap = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(pred_idx)])[0]
    overlay = show_cam_on_image(rgb_float, heatmap, use_rgb=True)

    if bird_mask.mean() > 0.01:
        fbar = float((heatmap * bird_mask).sum() / (heatmap.sum() + 1e-8)) * 100
    else:
        fbar = None

    return CLASS_NAMES[pred_idx], conf, fbar, overlay


# ---------------- UI LAYOUT ----------------
st.title("FocusAudit: Quantitative Shortcut & Saliency Auditor")
st.caption("Auditing Clever Hans background shortcuts in lightweight MobileNetV3-Small models using Grad-CAM++ & FBAR.")

base_model, deb_model, seg_model = load_models()

# Sidebar Controls
st.sidebar.header("1. Select Test Image")
source_mode = st.sidebar.radio("Image Source", ["Curated Waterbirds Samples", "Upload Custom Bird Image"])

selected_img = None
ground_truth_text = "Unknown (Custom Upload)"

if source_mode == "Curated Waterbirds Samples":
    with open("sample_images/samples_info.json", "r") as f:
        samples = json.load(f)
    options = {f"{s['filename']} ({s['group_name']})": s for s in samples}
    choice = st.sidebar.selectbox("Choose Sample", list(options.keys()))
    meta = options[choice]
    selected_img = Image.open(os.path.join("sample_images", meta["filename"])).convert("RGB")
    ground_truth_text = f"{CLASS_NAMES[meta['true_label']]} | Group: {meta['group_name']}"
else:
    uploaded = st.sidebar.file_uploader("Upload JPG/PNG Bird Image", type=["jpg", "jpeg", "png"])
    if uploaded:
        selected_img = Image.open(uploaded).convert("RGB")

st.sidebar.header("2. Counterfactual Stress-Test")
cf_mode = st.sidebar.selectbox(
    "Background Intervention",
    ["Original Image", "Counterfactual: Blur Background", "Counterfactual: Gray Background"],
    help="Mask or blur the background to test if the model relies on background shortcuts instead of the bird."
)

if selected_img is not None:
    orig_tensor = TRANSFORM(selected_img).unsqueeze(0).to(DEVICE)
    bird_mask = get_bird_mask(seg_model, orig_tensor)

    # Apply selected counterfactual intervention
    test_img = apply_counterfactual(selected_img, bird_mask, cf_mode)
    test_tensor = TRANSFORM(test_img).unsqueeze(0).to(DEVICE)
    rgb_float = np.array(test_img, dtype=np.float32) / 255.0

    # Run audit on both models
    b_pred, b_conf, b_fbar, b_overlay = audit_single_model(base_model, test_tensor, rgb_float, bird_mask)
    d_pred, d_conf, d_fbar, d_overlay = audit_single_model(deb_model, test_tensor, rgb_float, bird_mask)

    st.info(f"**Ground Truth:** {ground_truth_text}  |  **Active Test Mode:** {cf_mode}")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Input & Foreground Mask")
        st.image(test_img, caption=f"Evaluated Image ({cf_mode})", use_container_width=True)
        mask_vis = (bird_mask * 255).astype(np.uint8)
        st.image(mask_vis, caption="Extracted Bird Segmentation Mask", use_container_width=True)

    with col2:
        st.subheader("Baseline Model (Standard ERM)")
        st.metric("Prediction", f"{b_pred} ({b_conf:.1f}%)")
        st.metric("Object Focus (FBAR)", f"{b_fbar:.1f}%" if b_fbar is not None else "Mask N/A")
        st.image(b_overlay, caption="Baseline Grad-CAM++ Attention", use_container_width=True)

    with col3:
        st.subheader("FocusAudit Model (Debiased)")
        fbar_delta = f"{(d_fbar - b_fbar):+.1f}%" if (b_fbar is not None and d_fbar is not None) else None
        st.metric("Prediction", f"{d_pred} ({d_conf:.1f}%)")
        st.metric("Object Focus (FBAR)", f"{d_fbar:.1f}%" if d_fbar is not None else "Mask N/A", delta=fbar_delta)
        st.image(d_overlay, caption="Debiased Grad-CAM++ Attention", use_container_width=True)

    with st.expander("Benchmark Summary Table (Full Test Set Evaluation)"):
        summary_df = pd.DataFrame({
            "Model Variant": ["Baseline MobileNetV3-Small (ERM)", "FocusAudit MobileNetV3-Small (Debiased)"],
            "Overall Test Acc (%)": [76.35, 74.16],
            "Worst-Group Acc (%)": [20.40, 43.61],
            "Mean Object Focus FBAR (%)": [42.27, 50.14],
            "Trap-Group FBAR (%)": [46.63, 51.92],
        })
        st.dataframe(summary_df, use_container_width=True)
else:
    st.warning("Upload an image from the sidebar to run the audit.")