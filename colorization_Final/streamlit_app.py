"""X-CAD presentation demo for audited knife and wrench colorization."""
from pathlib import Path
import hashlib
import sys

import numpy as np
from PIL import Image
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

st.set_page_config(page_title="X-CAD | Threat Colorization", page_icon="??", layout="wide")

with st.sidebar:
    st.title("X-CAD")
    st.caption("Threat colorization research demo")
    threat = st.selectbox("Threat", ["knife", "wrench"],
                          format_func=lambda value: {"knife": "Pocket knife", "wrench": "Wrench / spanner"}[value])
    with st.expander("Advanced settings"):
        selected_device = st.selectbox("Inference device", ["auto", "cuda", "cpu"])
        st.caption("Auto uses CUDA when available. Changing device requires a new run.")
        st.write("RegionUNet ? mask-guided Lab chroma prediction ? seed-42 gallery checkpoints.")
    with st.expander("Experimental"):
        experimental = st.checkbox("Open syringe prototype")
        st.caption("Generic STCray model only. No locally validated syringe model or confidence estimate.")

if selected_device == "cuda" and not torch.cuda.is_available():
    st.warning("CUDA is unavailable in this environment; using CPU.")
    selected_device = "cpu"
device = torch.device("cuda" if selected_device == "auto" and torch.cuda.is_available()
                      else "cpu" if selected_device == "auto" else selected_device)


def syringe_demo():
    from threat_colorization.knife_demo import cleaned_ct_mask, predict, png_bytes
    st.title("Syringe ? experimental prototype")
    st.warning("No local syringe validation. Generated colors are exploratory; accuracy and calibrated confidence are unavailable.")
    upload = st.file_uploader("CT image", type=["png", "jpg", "jpeg", "tif", "tiff"])
    mask_upload = st.file_uploader("Optional binary mask", type=["png"])
    if upload is None:
        st.info("Upload an isolated object image to explore the generic pretrained model.")
        return
    rgb = np.asarray(Image.open(upload).convert("RGB")).copy()
    if mask_upload:
        mask_array = np.asarray(Image.open(mask_upload).convert("L"))
        if mask_array.shape != rgb.shape[:2] or not np.isin(mask_array, [0, 255]).all():
            raise ValueError("Use a 0/255 binary mask matching the image dimensions.")
        mask = mask_array == 255
    else:
        mask = cleaned_ct_mask(rgb)
    if not mask.any() or mask.all():
        raise ValueError("The mask must contain both foreground and background.")
    signature = hashlib.sha256(rgb.tobytes() + mask.tobytes() + str(device).encode()).hexdigest()
    if st.button("Run experimental colorization", type="primary"):
        path = ROOT / "models/stcray_pretrain_best.pt"
        provenance = {"checkpoint": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        with st.spinner("Running pretrained model?"):
            result, _ = predict(rgb, mask, provenance, str(device))
        st.session_state["syringe_result"] = (signature, result)
    saved = st.session_state.get("syringe_result")
    if saved and saved[0] == signature:
        left, right = st.columns(2)
        left.image(rgb, caption="Input", width="stretch")
        right.image(saved[1], caption="Experimental output", width="stretch")
        st.download_button("Download PNG", png_bytes(saved[1]), "syringe_experimental.png", "image/png")
    else:
        st.image(rgb, caption="Input ? ready to colorize", width="stretch")


try:
    if experimental:
        syringe_demo()
    elif threat == "knife":
        from threat_colorization.knife_demo import render
        render(device)
    else:
        from threat_colorization.wrench_demo import render
        render(device)
except (OSError, ValueError, RuntimeError) as exc:
    st.error(f"Unable to open the demo: {exc}. Check the input image and local model/data files.")
