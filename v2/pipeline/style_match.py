import numpy as np
import cv2
from PIL import Image


def match_style_to_background(
    threat_crop_rgb: Image.Image,
    bg_crop_rgb: Image.Image,
    noise_scale: float = 0.02,
    noise_clip_min: float = 1.0,
    noise_clip_max: float = 6.0,
) -> Image.Image:
    threat = np.array(threat_crop_rgb).astype(np.float32)
    bg = np.array(bg_crop_rgb).astype(np.float32)

    for c in range(3):
        t_mean, t_std = threat[..., c].mean(), threat[..., c].std() + 1e-6
        b_mean, b_std = bg[..., c].mean(), bg[..., c].std() + 1e-6
        threat[..., c] = (threat[..., c] - t_mean) * (b_std / t_std) + b_mean

    threat = np.clip(threat, 0, 255).astype(np.uint8)

    bg_gray = cv2.cvtColor(bg.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    local_noise_std = float(np.std(cv2.Laplacian(bg_gray, cv2.CV_64F))) * noise_scale
    local_noise_std = np.clip(local_noise_std, noise_clip_min, noise_clip_max)

    noise = np.random.normal(0, local_noise_std, threat.shape).astype(np.int16)
    threat = np.clip(threat.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return Image.fromarray(threat)
