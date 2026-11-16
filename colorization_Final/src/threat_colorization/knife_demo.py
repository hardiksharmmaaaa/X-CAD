"""Live reproduction of the audited four-way pocket knife comparison."""
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
import streamlit as st
import torch

from .cli import infer
from .color_space import read_image
from .model import RegionUNet

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent


@st.cache_data
def comparison_data():
    text = (ROOT / 'knife_four_way_comparison.htm').read_text(encoding='utf-8')
    data = json.loads(re.search(
        r'<script id="comparison-data" type="application/json">(.*?)</script>',
        text, re.S).group(1))
    # CT predictions must be computed live, never served from the HTML.
    for row in data['ct']:
        for key in ('ct', 'scratch', 'transfer'):
            row.pop(key)
    return data


def cleaned_ct_mask(rgb):
    """Exact stcray_v1 foreground extraction, including component connectivity."""
    gray = rgb.astype(np.float32).mean(2)
    corners = np.array([gray[0, 0], gray[0, -1], gray[-1, 0], gray[-1, -1]])
    labels, count = ndimage.label(np.abs(gray - np.median(corners)) > 18)
    if not count:
        raise ValueError('Empty CT foreground; upload a binary threat mask.')
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


@st.cache_resource
def load_comparison_model(path, digest, device):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Checkpoint differs from the comparison: {path}')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    model = RegionUNet(config['base_channels']).to(device)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval()
    return model, config


def predict(rgb, mask, provenance, device):
    model, config = load_comparison_model(
        str(WORKSPACE / provenance['checkpoint']), provenance['sha256'], device)
    foreground, meta = infer(model, rgb, mask, config['size'], torch.device(device))
    result = rgb.copy()
    result[mask] = foreground[mask]
    return result, meta


@st.cache_data(max_entries=8, show_spinner=False)
def predict_pair(rgb, mask, provenance, device):
    return {key: predict(rgb, mask, provenance[key], device)
            for key in ('scratch', 'transfer')}


def preview(rgb, box):
    x0, y0, x1, y1 = box
    image = Image.fromarray(rgb[y0:y1, x0:x1])
    if max(image.size) > 1000:
        scale = 1000 / max(image.size)
        image = image.resize((round(image.width * scale), round(image.height * scale)),
                             Image.Resampling.LANCZOS)
    return image


def png_bytes(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format='PNG')
    return buffer.getvalue()


def render(device, threat='knife', data=None):
    from .demo_ui import render as render_demo
    render_demo(device, threat, comparison_data() if data is None else data)
