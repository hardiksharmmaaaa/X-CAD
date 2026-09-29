"""Image normalization, editable cutouts and deterministic compositing."""
import hashlib
from io import BytesIO
import warnings

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 20_000_000


def decode(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError('Choose a PNG or JPEG up to 20 MB.')
    with warnings.catch_warnings():
        warnings.simplefilter('error', Image.DecompressionBombWarning)
        try:
            image = Image.open(BytesIO(data))
            if image.format not in ('PNG', 'JPEG') or getattr(image, 'n_frames', 1) != 1:
                raise ValueError('Use a single-frame PNG or JPEG.')
            w, h = image.size
            if w * h > MAX_PIXELS or max(w, h) > 8192 or min(w, h) < 8:
                raise ValueError('Images must be at least 8 pixels per side, at most 8192 per side and 20 megapixels.')
            if image.mode not in ('L', 'LA', 'RGB', 'RGBA', 'P', 'CMYK'):
                raise ValueError('Use an 8-bit PNG or JPEG.')
            image.load()
            image = ImageOps.exif_transpose(image)
            alpha = np.asarray(image.convert('RGBA').getchannel('A')).copy()
            rgb_image = image.convert('RGB')
            if image.info.get('icc_profile'):
                try:
                    profile = ImageCms.ImageCmsProfile(BytesIO(image.info['icc_profile']))
                    rgb_image = ImageCms.profileToProfile(image if image.mode == 'CMYK' else rgb_image,
                                                         profile, ImageCms.createProfile('sRGB'), outputMode='RGB')
                except Exception as exc:
                    raise ValueError('The image color profile could not be read. Export it as sRGB.') from exc
            rgb = np.asarray(rgb_image).copy()
            if np.any(alpha < 255):
                a = alpha[..., None].astype(np.float32) / 255
                rgb = np.rint(rgb * a + 255 * (1 - a)).astype(np.uint8)
            return rgb, alpha if np.any(alpha < 255) else None
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError('This file could not be decoded as a PNG or JPEG.') from exc


def candidate_mask(rgb, method='auto'):
    """Only remove background connected to the border, keeping interior holes editable."""
    h, w = rgb.shape[:2]
    if method == 'full':
        return np.full((h, w), 255, np.uint8)
    if method == 'grabcut':
        small = cv2.resize(rgb, (max(8, round(w * min(1, 768 / max(w, h)))),
                                 max(8, round(h * min(1, 768 / max(w, h))))))
        sh, sw = small.shape[:2]
        mask = np.zeros((sh, sw), np.uint8)
        cv2.setRNGSeed(42)
        cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), mask,
                    (1, 1, sw - 2, sh - 2), np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
        return cv2.resize(np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8),
                          (w, h), interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    polarity = method if method in ('white', 'black') else ('white' if np.median(border) > 127 else 'black')
    threshold = np.percentile(border, 50)
    background = gray >= max(190, threshold - 24) if polarity == 'white' else gray <= min(65, threshold + 24)
    _, labels = cv2.connectedComponents(background.astype(np.uint8), connectivity=8)
    border_labels = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    border_labels = border_labels[border_labels != 0]
    return np.where(np.isin(labels, border_labels), 0, 255).astype(np.uint8)


def bounds(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError('The cutout is empty. Use Keep to restore part of the threat.')
    return [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]


def save_png(path, array):
    temporary = path.with_suffix('.tmp')
    Image.fromarray(array).save(temporary, format='PNG')
    temporary.replace(path)


def preview(path, rgb, max_side=1200):
    im = Image.fromarray(rgb)
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    im.save(path, format='PNG')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def linear(rgb):
    v = rgb.astype(np.float32) / 255
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


def srgb(v):
    return np.rint(np.clip(np.where(v <= .0031308, 12.92 * v,
                                    1.055 * np.maximum(v, 0) ** (1 / 2.4) - .055), 0, 1) * 255).astype(np.uint8)


def composite(baggage, color, mask, transform, mode, strength, softness):
    """ROI-only blend, using canvas edge coordinates; exact preservation outside support."""
    bh, bw = baggage.shape[:2]
    x0, y0, x1, y1 = bounds(mask)
    # Crop only after colorization. Frontend places this same cropped rectangle.
    color = color[y0:y1, x0:x1]
    mask = mask[y0:y1, x0:x1]
    h, w = mask.shape
    scale = transform['scale']
    angle = np.deg2rad(transform['rotation'])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) * scale
    # Canvas maps edge-space center (w/2,h/2) to (x,y). OpenCV maps pixel centers.
    translation = np.array([transform['x'] - .5, transform['y'] - .5]) - rotation @ np.array([(w - 1) / 2, (h - 1) / 2])
    corners = np.array([[-.5, -.5], [w - .5, -.5], [w - .5, h - .5], [-.5, h - .5]]) @ rotation.T + translation
    low, high = corners.min(axis=0), corners.max(axis=0)
    if np.any(low < -.51) or high[0] > bw - .49 or high[1] > bh - .49:
        raise ValueError('The threat extends beyond the baggage image. Move it inward or reduce its size.')
    left, top = np.maximum(0, np.floor(low).astype(int) - 2)
    right, bottom = np.minimum([bw, bh], np.ceil(high).astype(int) + 3)
    matrix = np.column_stack([rotation, translation - [left, top]]).astype(np.float32)
    a = mask.astype(np.float32) / 255
    # Inward feathering avoids adding support beyond the reviewed mask.
    if softness > 0:
        distance = cv2.distanceTransform(np.pad((mask > 0).astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        a *= np.clip(distance * scale / softness, 0, 1)
    size = (int(right - left), int(bottom - top))
    warped_a = cv2.warpAffine(a, matrix, size, flags=cv2.INTER_LINEAR)
    premult = cv2.warpAffine(linear(color) * a[..., None], matrix, size, flags=cv2.INTER_LINEAR)
    threat = premult / np.maximum(warped_a[..., None], 1e-8)
    # Match the exported 8-bit alpha exactly, including its zero-support pixels.
    warped_a = np.rint(warped_a * 255) / 255
    roi = baggage[top:bottom, left:right]
    bg = linear(roi)
    alpha = warped_a[..., None] * strength
    target = bg * threat if mode == 'xray' else threat
    pixels = srgb(bg * (1 - alpha) + target * alpha)
    output = baggage.copy()
    support = (warped_a > 0) & (strength > 0)
    output[top:bottom, left:right][support] = pixels[support]
    placed = np.zeros((bh, bw), np.uint8)
    placed[top:bottom, left:right] = np.rint(warped_a * 255).astype(np.uint8)
    return output, placed
