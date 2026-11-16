"""Wrench inputs and locked models from the audited stcray_v1 gallery."""
import json
from pathlib import Path, PureWindowsPath

import numpy as np
import streamlit as st

from .color_space import read_image
from .data import read_mask
from .knife_demo import WORKSPACE, preview

RUN = WORKSPACE / 'UNET_exp/runs/stcray_v1'


def workspace_source(value):
    """Relocate manifest paths recorded before the X-CAD workspace moved."""
    parts = PureWindowsPath(value).parts
    if 'X-CAD' in parts:
        return Path(*parts[parts.index('X-CAD') + 1:]).as_posix()
    if PureWindowsPath(value).is_absolute():
        raise ValueError(f'Cannot relocate manifest path: {value}')
    return Path(*parts).as_posix()


@st.cache_data
def comparison_data():
    locks = json.loads((RUN / 'locked_checkpoints.json').read_text())
    ct_manifest = WORKSPACE / 'UNET_exp/data/threat_manifests/wrench_ct.json'
    ct = json.loads(ct_manifest.read_text())['records']
    references = json.loads((RUN / 'target_manifests_reviewed.json').read_text())['wrench']
    provenance = {}
    for key, kind in [('scratch', 'fresh'), ('transfer', 'transfer')]:
        locked = locks[f'wrench_{kind}_42']
        provenance[key] = {
            'checkpoint': workspace_source(locked['path']),
            'sha256': locked['sha256'], 'seed': 42,
        }
    provenance['report'] = 'UNET_exp/runs/stcray_v1/report/result.html'
    provenance['ct_processing'] = 'Original CT; largest-component mask; tight ROI; original luminance and background preserved.'
    provenance['registration'] = 'Independent scanner references, not paired CT ground truth.'
    return {
        'ct': [dict(id=r['id'], name=Path(r['image']).name,
                    source=workspace_source(r['image']), pixel_sha256=r['image_sha256']) for r in ct],
        'references': [dict(id=r['id'], name=PureWindowsPath(r['image']).name,
                            source=workspace_source(r['image']), mask=workspace_source(r['mask']),
                            split=r['split'], pixel_sha256=r['image_sha256']) for r in references],
        'default_reference': next(i for i, r in enumerate(references) if r['split'] == 'test'),
        'provenance': provenance,
    }


@st.cache_data
def reference_preview(source, mask_source):
    rgb = read_image(WORKSPACE / source)
    mask = read_mask(WORKSPACE / mask_source, rgb.shape[:2])
    ys, xs = np.where(mask)
    box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    return preview(rgb, box)


def render(device):
    from .knife_demo import render as render_comparison
    render_comparison(device, threat='wrench', data=comparison_data())
