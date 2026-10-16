"""Appearance-distribution metrics over feature embeddings: FID and KID.

No ``clean-fid`` / ``scikit-learn`` dependency: the Frechet distance and the
polynomial-kernel MMD are implemented directly on numpy / scipy / torch. Weight
loading is wrapped so a missing internet connection degrades to a deterministic
randomly-initialised backbone instead of crashing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as functional
import torchvision
from torchvision.models import Inception_V3_Weights, ResNet18_Weights

from ..utils.io import load_image
from ..utils.logging import get_logger

logger = get_logger("evaluation.appearance")

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_DEFAULT_SIZES = {"inception": 299, "resnet18": 224}
_DEFAULT_DIMS = {"inception": 2048, "resnet18": 512}


def _resolve_device(device: str | torch.device) -> torch.device:
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable; using CPU instead")
        return torch.device("cpu")
    return resolved


def _load_with_fallback(
    factory: Callable[[object], torch.nn.Module], weights, label: str
) -> torch.nn.Module:
    """Load ``weights`` if possible, else return the same architecture untrained."""
    try:
        return factory(weights)
    except Exception as exc:  # pragma: no cover - depends on network / cache state
        logger.warning(
            "could not load %s weights (%s); falling back to seeded random init", label, exc
        )
        torch.manual_seed(0)
        return factory(None)


def _preferred_weights(name: str):
    """Pick the best available torchvision weights enum entry for a backbone.

    The FID-standard Inception tap is ``IMAGENET1K_FEATURES`` where torchvision
    exposes it; older/newer releases only ship ``IMAGENET1K_V1``.  Either is fine
    for a frozen feature tap.
    """
    enum = Inception_V3_Weights if name == "inception" else ResNet18_Weights
    for attribute in ("IMAGENET1K_FEATURES", "IMAGENET1K_V1", "DEFAULT"):
        if hasattr(enum, attribute):
            return getattr(enum, attribute)
    return None


def _build_backbone(name: str, device: torch.device) -> tuple[torch.nn.Module, int]:
    if name == "inception":
        model = _load_with_fallback(
            lambda weights: torchvision.models.inception_v3(weights=weights),
            _preferred_weights("inception"),
            "inception_v3",
        )
    else:  # resnet18
        model = _load_with_fallback(
            lambda weights: torchvision.models.resnet18(weights=weights),
            _preferred_weights("resnet18"),
            "resnet18",
        )
    # Tap the pooled penultimate features (the FID-standard layer) by dropping fc.
    model.fc = torch.nn.Identity()
    model.to(device)
    model.eval()
    return model, _DEFAULT_DIMS[name]


class FeatureExtractor:
    """A torchvision backbone frozen as a fixed feature tap."""

    SUPPORTED = ("inception", "resnet18")

    def __init__(
        self, name: str = "inception", device: str = "cuda", dims: int | None = None
    ) -> None:
        if name not in self.SUPPORTED:
            raise ValueError(f"unsupported feature extractor {name!r}; expected {self.SUPPORTED}")
        self.name = name
        self.dims = int(dims) if dims is not None else None
        self.device = _resolve_device(device)
        self.model, self.out_dim = _build_backbone(name, self.device)
        self.size = _DEFAULT_SIZES[name]
        self.mean = _IMAGENET_MEAN
        self.std = _IMAGENET_STD

    @torch.no_grad()
    def encode(self, batch: torch.Tensor) -> np.ndarray:
        """Run a ``(N, 3, H, W)`` ImageNet-normalised batch and return ``(N, D)``."""
        out = self.model(batch.to(self.device))
        if isinstance(out, (tuple, list)):
            out = out[0]
        features = out.detach().float().cpu().numpy()
        if self.dims is not None:
            features = features[:, : self.dims]
        return features.astype(np.float32)


def _as_rgb_uint8(item) -> np.ndarray:
    """Coerce a path or array-like into an ``HxWx3`` uint8 RGB array."""
    if isinstance(item, (str, Path)):
        array = load_image(item, mode="RGB")
    else:
        array = np.asarray(item)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    if array.ndim != 3 or array.shape[2] not in (1, 3, 4):
        raise ValueError(f"expected an HxWxC image, got shape {array.shape}")
    if array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)
    else:
        array = array[..., :3]
    array = np.asarray(array)
    if np.issubdtype(array.dtype, np.floating):
        scaled = array * 255.0 if float(np.nanmax(array, initial=0.0)) <= 1.0 + 1e-6 else array
        return np.clip(np.round(scaled), 0, 255).astype(np.uint8)
    return np.clip(array, 0, 255).astype(np.uint8)


def _to_tensor(rgb_uint8: np.ndarray, size: int) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(rgb_uint8)).permute(2, 0, 1).float() / 255.0
    tensor = functional.interpolate(
        tensor.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False, antialias=True
    )
    return tensor[0]


def _iter_items(images: Iterable) -> list:
    if isinstance(images, np.ndarray) and images.ndim == 4:
        return list(images)
    if isinstance(images, np.ndarray) and images.ndim == 3:
        return [images]
    return list(images)


def _empty_features(out_dim: int, dims: int | None) -> np.ndarray:
    return np.zeros((0, out_dim if dims is None else dims), dtype=np.float32)


def extract_features(
    images: Sequence | np.ndarray,
    extractor: FeatureExtractor,
    *,
    batch_size: int = 32,
    size: int = 299,
) -> np.ndarray:
    """Extract ``(N, D)`` float32 features from paths or HxWx3 uint8 arrays."""
    items = _iter_items(images)
    if not items:
        return _empty_features(extractor.out_dim, extractor.dims)
    tensors = [_to_tensor(_as_rgb_uint8(item), size) for item in items]
    mean = torch.tensor(extractor.mean, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(extractor.std, dtype=torch.float32).view(1, 3, 1, 1)
    chunks: list[np.ndarray] = []
    for start in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[start : start + batch_size], dim=0)
        batch = (batch - mean) / std
        chunks.append(extractor.encode(batch))
    return np.concatenate(chunks, axis=0).astype(np.float32)


def _as_2d(features) -> np.ndarray:
    array = np.asarray(features, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError(f"features must be 2-D, got shape {array.shape}")
    return array


def _covariance(features: np.ndarray) -> np.ndarray:
    if features.shape[0] < 2:
        raise ValueError("need at least two samples to estimate a covariance")
    return np.atleast_2d(np.cov(features, rowvar=False)).astype(np.float64)


def _matrix_sqrt_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Numerically safe ``sqrtm(a @ b)``, symmetrised, with an eigen fallback."""
    product = a @ b
    covmean: np.ndarray | None
    try:
        covmean, _ = scipy.linalg.sqrtm(product, disp=False)
    except Exception:  # pragma: no cover - defensive
        covmean = None
    if covmean is None or np.iscomplexobj(covmean) or not np.all(np.isfinite(covmean)):
        sym = 0.5 * (product + product.T)
        eigenvalues, eigenvectors = np.linalg.eigh(sym)
        eigenvalues = np.clip(eigenvalues, 0.0, None)
        covmean = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T
    covmean = np.real(covmean)
    return 0.5 * (covmean + covmean.T)


def frechet_distance(features_a, features_b) -> float:
    """Frechet (Wasserstein-2) distance between two Gaussian feature fits."""
    a = _as_2d(features_a)
    b = _as_2d(features_b)
    if a.shape[1] != b.shape[1]:
        raise ValueError("feature dimensions must match")
    diff = a.mean(axis=0) - b.mean(axis=0)
    sigma_a = _covariance(a)
    sigma_b = _covariance(b)
    covmean = _matrix_sqrt_product(sigma_a, sigma_b)
    value = float(diff @ diff + np.trace(sigma_a) + np.trace(sigma_b) - 2.0 * np.trace(covmean))
    if not np.isfinite(value):
        return float("nan")
    return float(max(value, 0.0))


def _poly3_kernel(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    degree3 = (x @ y.T) / x.shape[1] + 1.0
    return degree3**3


def _mmd2_poly3(x: np.ndarray, y: np.ndarray) -> float:
    """Unbiased MMD^2 with the degree-3 polynomial kernel."""
    m, n = x.shape[0], y.shape[0]
    kxx = _poly3_kernel(x, x)
    kyy = _poly3_kernel(y, y)
    kxy = _poly3_kernel(x, y)
    sum_xx = kxx.sum() - np.trace(kxx)
    sum_yy = kyy.sum() - np.trace(kyy)
    return float(
        sum_xx / (m * (m - 1)) + sum_yy / (n * (n - 1)) - 2.0 * kxy.mean()
    )


def kid(
    features_a,
    features_b,
    *,
    subsets: int = 50,
    subset_size: int | None = None,
    seed: int = 0,
) -> tuple[float, float]:
    """Kernel Inception Distance: ``(mean, std)`` of unbiased MMD^2 over subsets."""
    a = _as_2d(features_a)
    b = _as_2d(features_b)
    if a.shape[1] != b.shape[1]:
        raise ValueError("feature dimensions must match")
    size = min(subset_size if subset_size is not None else a.shape[0], a.shape[0], b.shape[0])
    if size < 2:
        raise ValueError("subset_size must be >= 2")
    if subsets <= 0:
        raise ValueError("subsets must be positive")
    rng = np.random.default_rng(seed)
    values = np.empty(subsets, dtype=np.float64)
    for index in range(subsets):
        idx_a = rng.choice(a.shape[0], size=size, replace=False)
        idx_b = rng.choice(b.shape[0], size=size, replace=False)
        values[index] = _mmd2_poly3(a[idx_a], b[idx_b])
    return float(values.mean()), float(values.std())


def evaluate_appearance(
    real_images,
    fake_images,
    *,
    name: str = "inception",
    device: str = "cuda",
    batch_size: int = 32,
    dims: int | None = None,
    compute_kid: bool = True,
) -> dict:
    """Full FID/KID report for two image collections."""
    extractor = FeatureExtractor(name=name, device=device, dims=dims)
    real_features = extract_features(
        real_images, extractor, batch_size=batch_size, size=extractor.size
    )
    fake_features = extract_features(
        fake_images, extractor, batch_size=batch_size, size=extractor.size
    )
    report = {
        "fid": float("nan"),
        "kid_mean": None,
        "kid_std": None,
        "n_real": int(real_features.shape[0]),
        "n_fake": int(fake_features.shape[0]),
        "feature": name,
    }
    if real_features.shape[0] < 2 or fake_features.shape[0] < 2:
        logger.warning(
            "FID/KID require >=2 images per side (got %d real, %d fake); reporting nan",
            real_features.shape[0],
            fake_features.shape[0],
        )
        return report
    report["fid"] = frechet_distance(real_features, fake_features)
    if compute_kid:
        kid_mean, kid_std = kid(real_features, fake_features)
        report["kid_mean"] = kid_mean
        report["kid_std"] = kid_std
    return report
