"""Presentation UI; metrics are measured only against registered X-ray targets."""
import base64
import hashlib
import io
import json
import time

import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import torch

from .color_space import read_image, rgb_to_lab, lab_to_rgb
from .data import read_mask
from .knife_demo import WORKSPACE, cleaned_ct_mask, predict, preview, png_bytes

RUN = WORKSPACE / 'UNET_exp/runs/stcray_v1'
MODEL_NAMES = {'scratch': 'Scratch RegionUNet', 'transfer': 'STCray + local fine-tuning'}
CHROMA_TOLERANCE = 10.0


def reconstruction_metrics(target, prediction, mask, tolerance=CHROMA_TOLERANCE):
    """A measured tolerance pass rate, never a probability or confidence estimate."""
    if target.shape != prediction.shape or mask.shape != target.shape[:2] or not mask.any():
        raise ValueError('Reconstruction metrics require aligned images and a nonempty mask.')
    delta = (rgb_to_lab(prediction)[..., 1:] - rgb_to_lab(target)[..., 1:])[mask]
    distances = np.linalg.norm(delta, axis=1)
    return {'chroma_match_percent': float(100 * np.mean(distances <= tolerance)),
            'chroma_tolerance_lab': float(tolerance),
            'normalized_ab_mae': float(np.abs(delta).mean() / 128),
            'mean_chroma_distance_lab': float(distances.mean()),
            'metric_space': 'Original-resolution RGB output converted to Lab; foreground only',
            'calibrated_confidence': None}


@st.cache_data
def xray_records(threat):
    from .wrench_demo import workspace_source
    key = 'pocket_knife' if threat == 'knife' else 'wrench'
    records = json.loads((RUN / 'target_manifests_reviewed.json').read_text())[key]
    return [dict(row, image=workspace_source(row['image']), mask=workspace_source(row['mask']))
            for row in records if row['split'] == 'test']


def grayscale(rgb):
    lab = rgb_to_lab(rgb)
    lab[..., 1:] = 0
    return np.rint(lab_to_rgb(lab) * 255).astype(np.uint8)


def mask_overlay(rgb, mask):
    result = rgb.copy()
    result[mask] = np.rint(rgb[mask] * .60 + np.array([40, 225, 175]) * .40).astype(np.uint8)
    return result


def framed_image(rgb, box):
    """Equal-sized display canvases without distorting image proportions."""
    return ImageOps.pad(preview(rgb, box), (900, 560), color='#101925', method=Image.Resampling.LANCZOS)


def navigate(key, step, count):
    st.session_state[key] = max(0, min(count - 1, st.session_state.get(key, 0) + step))


def view_selector(label, count, key):
    previous, select, following = st.columns([1, 4, 1])
    current = st.session_state.get(key, 0)
    previous.button('Previous', key=key+'_prev', disabled=current == 0,
                    on_click=navigate, args=(key, -1, count))
    index = select.selectbox(label, range(count), key=key,
                             format_func=lambda i: f'View {i+1:02d} of {count}')
    following.button('Next', key=key+'_next', disabled=current == count-1,
                     on_click=navigate, args=(key, 1, count))
    return index


def load_input(threat, data, mode):
    if mode == 'X-ray reconstruction':
        records = xray_records(threat)
        index = view_selector('Held-out X-ray view', len(records), threat+'_xray_view')
        row = records[index]
        rgb = read_image(WORKSPACE / row['image'])
        mask = read_mask(WORKSPACE / row['mask'], rgb.shape[:2])
        # pack_region supplies only L and mask to the model, never target a/b.
        return rgb, mask, grayscale(rgb), rgb, f'Held-out X-ray {index+1:02d}', row['image']
    source = st.radio('Input source', ['Sample views', 'Upload image'], horizontal=True, key=threat+'_source')
    if source == 'Sample views':
        index = view_selector('CT view', len(data['ct']), threat+'_ct_view')
        row = data['ct'][index]
        rgb = read_image(WORKSPACE / row['source'])
        return rgb, cleaned_ct_mask(rgb), rgb, None, f'CT view {index+1:02d}', row['source']
    upload = st.file_uploader('CT image', type=['png', 'jpg', 'jpeg', 'tif', 'tiff'], key=threat+'_ct_upload')
    mask_upload = st.file_uploader('Optional binary mask (0 / 255)', type=['png'], key=threat+'_mask_upload')
    if upload is None:
        return None
    rgb = np.asarray(Image.open(upload).convert('RGB')).copy()
    if mask_upload is None:
        try:
            mask = cleaned_ct_mask(rgb)
        except ValueError as exc:
            raise ValueError('No foreground detected. Upload a binary mask or choose another image.') from exc
    else:
        mask_array = np.asarray(Image.open(mask_upload).convert('L'))
        if mask_array.shape != rgb.shape[:2] or not np.isin(mask_array, [0, 255]).all():
            raise ValueError('Use a 0/255 mask with exactly the same dimensions as your CT image.')
        mask = mask_array == 255
    if not mask.any() or mask.all():
        raise ValueError('The mask must include both an object and background. Please correct the mask.')
    return rgb, mask, rgb, None, upload.name, upload.name


def request_key(rgb, mask, mode, source, device, provenance):
    digest = hashlib.sha256(rgb.tobytes() + mask.tobytes())
    digest.update(json.dumps([rgb.shape, mode, source, str(device), provenance], sort_keys=True).encode())
    return digest.hexdigest()


def execute(inputs, data, device, mode, key):
    rgb, mask, display, target, label, source = inputs
    results, metrics = {}, {}
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    for model in MODEL_NAMES:
        results[model] = predict(rgb, mask, data['provenance'][model], str(device))
        if target is not None:
            metrics[model] = reconstruction_metrics(target, results[model][0], mask)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return dict(key=key, results=results, metrics=metrics, display=display, target=target,
                mask=mask, label=label, source=source, mode=mode, device=str(device),
                seconds=elapsed, provenance=data['provenance'])


def experiment_results(threat):
    st.subheader('What the experiments measure')
    st.write('Held-out views of the same physical objects. Scores measure X-ray chroma reconstruction; they do not measure CT color accuracy.')
    summary = json.loads((RUN / 'report/summary.json').read_text())
    rows = []
    for kind, title in [('pocket_knife', 'Pocket knife'), ('wrench', 'Wrench')]:
        for model, label in [('fresh', 'Scratch'), ('transfer', 'STCray + fine-tuning')]:
            run = summary['target_runs'][kind][model]
            rows.append({'Threat': title, 'Model': label, 'Mean normalized ab MAE': run['mean_ab_mae'],
                         'Seed standard deviation': run['seed_sd'], 'Seeds': '42, 123, 2026'})
    st.dataframe(rows, hide_index=True)
    st.caption('Lower MAE is better. Packed 256 × 256 foreground error before RGB conversion. These values are not directly comparable to the original-resolution score in the live reconstruction view.')
    st.write('Knife: 31 train / 8 validation / 9 test views. Wrench: 30 / 8 / 8. Each split also excludes four boundary views.')
    st.info('Scratch is the knife default; transfer is the wrench default based on family-average results. Seed 42 reproduces the existing galleries; it is not a new test-selected optimum.')
    with st.expander('Baselines and validation curves'):
        kind = 'pocket_knife' if threat == 'knife' else 'wrench'
        values = summary['target_runs'][kind]
        st.dataframe([{'Baseline': label, 'Normalized ab MAE': values[field]}
            for field, label in [('grayscale_ab_mae', 'Grayscale'), ('constant_train_ab_mae', 'Train-median color'),
                                 ('brightness_lut_ab_mae', 'Train-only brightness lookup'), ('stcray_only_ab_mae', 'STCray only')]], hide_index=True)
        for column, model in zip(st.columns(2), ('fresh', 'transfer')):
            column.image(str(RUN / 'report' / f'curve_{kind}_{model}_42.png'), width='stretch')


def display_result(record, threat, model, compare, overlay):
    results = record['results']
    box = results[model][1]['box']
    shown_input = mask_overlay(record['display'], record['mask']) if overlay else record['display']
    panels = [('Input' + (' · mask overlay' if overlay else ''), shown_input)]
    if compare:
        panels.extend((MODEL_NAMES[key], results[key][0]) for key in MODEL_NAMES)
    else:
        panels.append((MODEL_NAMES[model], results[model][0]))
    if record['target'] is not None:
        panels.append(('Matching scanner target', record['target']))
    st.caption(f"Displayed result: {record['label']} · {record['mode']} · {record['display'].shape[1]} × {record['display'].shape[0]} · {record['device'].upper()}")
    for column, (label, rgb) in zip(st.columns(len(panels)), panels):
        with column:
            st.markdown(f'**{label}**')
            st.image(framed_image(rgb, box), width='stretch')
    if record['target'] is not None:
        metrics = record['metrics'][model]
        first, second, third = st.columns(3)
        first.metric('Chroma match · within 10 Lab units', f"{metrics['chroma_match_percent']:.1f}%")
        second.metric('Normalized ab MAE', f"{metrics['normalized_ab_mae']:.4f}")
        third.metric('Calibrated confidence', 'Not available')
        st.caption('Measured foreground pixel match, not confidence or material-identification accuracy. A pixel passes when √(Δa² + Δb²) ≤ 10 Lab units. The fixed tolerance is a demo criterion, not a validated acceptance standard.')
        if compare:
            st.dataframe([{'Model': MODEL_NAMES[key], 'Pixels within tolerance (%)': record['metrics'][key]['chroma_match_percent'],
                           'Normalized ab MAE': record['metrics'][key]['normalized_ab_mae']} for key in MODEL_NAMES], hide_index=True)
    with st.expander('Inspect enlarged images'):
        selected = st.selectbox('Enlarge panel', range(len(panels)), format_func=lambda i: panels[i][0], key=threat+'_enlarge')
        st.image(preview(panels[selected][1], box), width='stretch')
    with st.expander('Download'):
        download_model = st.selectbox('Output model', list(MODEL_NAMES), format_func=MODEL_NAMES.get, index=list(MODEL_NAMES).index(model), key=threat+'_download_model')
        output_format = st.selectbox('Format', ['Original background', 'White background', 'Transparent PNG'], key=threat+'_format')
        rgb = results[download_model][0]
        mask = record['mask']
        if output_format == 'White background':
            rgb = np.where(mask[..., None], rgb, 255).astype(np.uint8)
        elif output_format == 'Transparent PNG':
            rgb = np.dstack((rgb, mask.astype(np.uint8) * 255))
        st.download_button('Download PNG', png_bytes(rgb), file_name=f'{threat}_{download_model}.png', mime='image/png', key=threat+'_download')
    metadata = {key: record[key] for key in ('label', 'source', 'mode', 'device', 'seconds', 'provenance', 'metrics')}
    metadata['roi'] = box
    with st.expander('Model and input details'):
        st.write('RegionUNet · 256 × 256 input · brightness + binary mask → Lab a/b chroma. Both models run on request; display controls reuse the saved result.')
        if record['target'] is None:
            st.caption('Scanner examples provide visual context. CT color accuracy requires an aligned color target; calibrated confidence is not available for these models.')
        st.json(metadata)
        st.download_button('Download metadata', json.dumps(metadata, indent=2), file_name=f'{threat}_metadata.json', mime='application/json', key=threat+'_metadata')


def independent_reference(data, threat):
    st.markdown('**Scanner image · visual reference**')
    index = st.selectbox('Scanner example', range(len(data['references'])), index=data['default_reference'],
                         format_func=lambda i: f"Example {i+1:02d} · {data['references'][i]['split']}", key=threat+'_ref')
    row = data['references'][index]
    if 'image' in row:
        image = Image.open(io.BytesIO(base64.b64decode(row['image'].split(',', 1)[1])))
    else:
        from .wrench_demo import reference_preview
        image = reference_preview(row['source'], row['mask'])
    st.image(image, width='content')


def render(device, threat, data):
    name = 'Pocket knife' if threat == 'knife' else 'Wrench / spanner'
    st.title('Threat Colorization')
    st.caption(f'{name} · Inspect the input, compare learned colors, and explore the evidence.')
    demo, evidence = st.tabs(['Live demo', 'Experiment results'])
    with evidence:
        experiment_results(threat)
    with demo:
        mode = st.radio('Task', ['CT colorization', 'X-ray reconstruction'], horizontal=True, key=threat+'_task')
        if mode == 'X-ray reconstruction':
            st.caption('Held-out same-object X-rays: only brightness and the mask enter the network. Original color supplies the matching evaluation target.')
        inputs = None
        try:
            inputs = load_input(threat, data, mode)
        except (ValueError, OSError) as exc:
            st.error(str(exc))
        default = 'scratch' if threat == 'knife' else 'transfer'
        model = st.selectbox('Display model', list(MODEL_NAMES), index=list(MODEL_NAMES).index(default),
                             format_func=lambda key: MODEL_NAMES[key] + (' · default' if key == default else ''), key=threat+'_model')
        first, second = st.columns(2)
        compare = first.checkbox('Compare models', key=threat+'_compare')
        overlay = second.checkbox('Show mask overlay', key=threat+'_overlay')
        key = request_key(inputs[0], inputs[1], mode, inputs[5], device, data['provenance']) if inputs else None
        run = st.button('Run colorization', type='primary', disabled=inputs is None, key=threat+'_run')
        result_key = threat+'_result'
        computed = False
        if run:
            try:
                with st.spinner('Running both models…'):
                    st.session_state[result_key] = execute(inputs, data, device, mode, key)
                computed = True
                st.success('New result computed. Display controls now reuse this result.')
            except (ValueError, OSError, RuntimeError) as exc:
                st.error(f'Unable to run colorization: {exc}. Check the input mask, model files, and selected device.')
        record = st.session_state.get(result_key)
        if record:
            if record['key'] != key:
                st.warning(f"Input or settings changed. Showing the previous result for {record['label']}; press Run colorization to update.")
            st.caption(f"{'Fresh computation' if computed else 'Saved result · no new inference'} · last run {record['seconds']:.2f} s for both models, including model loading when needed")
            display_result(record, threat, model, compare, overlay)
        elif inputs:
            rgb, mask, display, _, label, _ = inputs
            ys, xs = np.where(mask)
            box = [int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)]
            st.image(framed_image(mask_overlay(display, mask) if overlay else display, box), caption=f'{label} · ready to colorize', width='stretch')
            st.info('Choose a view and press Run colorization. No inference runs when browsing inputs.')
        else:
            st.info('Upload a CT image to begin. A binary mask is optional for isolated objects.')
        if mode == 'CT colorization' and st.checkbox('Show visual reference', key=threat+'_show_reference'):
            independent_reference(data, threat)
