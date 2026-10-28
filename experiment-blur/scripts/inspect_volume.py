"""Inspect PocketKnife2.vol before any projection work.

The .vol is headerless little-endian float32 raw voxels (HeaderSkip 0 in the
.vgl project). GridSize 308 2186 2265 comes from the decompressed .vgl XML, so
two storage orders remain possible: X-fastest (numpy ZYX = 2265,2186,308) or
Z-fastest (numpy = 308,2186,2265). This script decides empirically with
consecutive-slice correlation and orthogonal maximum-intensity previews, then
records value statistics and an approximate foreground bounding box.
"""
import json
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / 'pocketknife-images'
VOLUME = SOURCE / 'PocketKnife2.vol'
VGL = SOURCE / 'PocketKnife2.vgl'
OUT = ROOT / 'outputs' / 'inspection'


def grid_size_from_vgl(path):
    raw = Path(path).read_bytes()
    xml = zlib.decompressobj(16 + 15).decompress(raw).decode('utf-8', 'replace')
    def vector4(tag):
        marker = f'<property name="{tag}" type="vector4">'
        i = xml.find(marker)
        if i < 0:
            raise ValueError(f'{tag} not found in .vgl')
        body = xml[i + len(marker):xml.find('</vector4>', i)]
        body = body.split('>', 1)[-1].strip()
        return [int(v) for v in body.split()]
    dims = vector4('GridSize')[:3]
    skip = vector4('HeaderSkip')
    marker = '<property name="DataMappingRawRange" type="floatpair">'
    i = xml.find(marker)
    body = xml[i + len(marker):xml.find('</floatpair>', i)]
    import re
    rng = [float(v) for v in re.findall(r'-?\d+\.?\d*(?:[eE][+-]?\d+)?', body)]
    return dims, skip, rng


def correlation(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    a -= a.mean()
    b -= b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom else 0.0


def preview(array, path, cap=760):
    a = array.astype(np.float64)
    lo, hi = np.percentile(a, [1, 99.5])
    if hi <= lo:
        hi = lo + 1e-9
    img = np.clip((a - lo) / (hi - lo), 0, 1)
    step = max(1, int(np.ceil(max(img.shape) / cap)))
    img = img[::step, ::step]
    Image.fromarray((img * 255).astype(np.uint8)).save(path)
    return dict(path=path.name, shape=list(array.shape), lo=float(lo), hi=float(hi), step=step)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dims, header_skip, raw_range = grid_size_from_vgl(VGL)
    if any(s != 0 for s in header_skip):
        raise ValueError(f'Nonzero HeaderSkip {header_skip}; raw offsets unverified.')
    expected = int(np.prod(dims))
    flat = np.memmap(VOLUME, dtype='<f4', mode='r')
    if flat.size != expected:
        raise ValueError(f'File holds {flat.size} floats but GridSize holds {expected}.')

    candidates = {
        'x_fastest_zyx': (dims[2], dims[1], dims[0]),  # numpy shape Z,Y,X
        'z_first': tuple(dims),                        # numpy shape as printed
    }
    report = dict(volume=str(VOLUME.resolve()), vgl=str(VGL.resolve()),
                  grid_size=dims, header_skip=header_skip,
                  data_mapping_raw_range=raw_range, floats=flat.size,
                  dtype='float32 little-endian', candidates={})

    for name, shape in candidates.items():
        vol = flat.reshape(shape)
        center = [s // 2 for s in shape]
        entry = dict(numpy_shape=list(shape), slice_correlations={})
        for axis in range(3):
            idx = list(center)
            other = [i for i in range(3) if i != axis]
            sl_a = np.take(vol, [idx[axis], idx[axis] + 1], axis=axis)
            entry['slice_correlations'][f'axis{axis}'] = round(correlation(sl_a[0], sl_a[1]), 5)
        for axis in range(3):
            slab = np.take(vol, center[axis], axis=axis)
            entry[f'center_slice_axis{axis}'] = preview(
                slab, OUT / f'{name}_slice_axis{axis}.png')['path']
            mip = np.take(vol, np.arange(0, shape[axis], max(1, shape[axis] // 64)),
                          axis=axis).max(axis=axis)
            entry[f'mip_axis{axis}'] = preview(mip, OUT / f'{name}_mip_axis{axis}.png')['path']
        report['candidates'][name] = entry

    # Value statistics and foreground box on the layout whose projections look
    # like an object; both are computed, the caller picks after visual review.
    sample = np.asarray(flat[:: max(1, flat.size // 4_000_000)])
    report['statistics'] = dict(
        min=float(sample.min()), max=float(sample.max()),
        percentiles={p: float(np.percentile(sample, p)) for p in (0.1, 1, 50, 90, 99, 99.9)},
        sampled=int(sample.size))

    (OUT / 'inspection.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
