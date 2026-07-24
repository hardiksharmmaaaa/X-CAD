import os
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Optional


def compute_fid(real_dir: str, fake_dir: str, device: str = "cuda", batch_size: int = 32, dims: int = 2048) -> float:
    try:
        from cleanfid import fid
        score = fid.compute_fid(
            fdir1=real_dir,
            fdir2=fake_dir,
            device=device,
            batch_size=batch_size,
            dims=dims,
            num_workers=4,
        )
        return float(score)
    except ImportError:
        raise ImportError("clean-fid is required for FID computation. pip install clean-fid")


def compute_lpips(real_dir: str, fake_dir: str, net: str = "alex") -> float:
    try:
        import lpips
        import torch
        loss_fn = lpips.LPIPS(net=net).eval().to("cuda" if torch.cuda.is_available() else "cpu")
        real_paths = sorted(Path(real_dir).glob("*.png")) + sorted(Path(real_dir).glob("*.jpg"))
        fake_paths = sorted(Path(fake_dir).glob("*.png")) + sorted(Path(fake_dir).glob("*.jpg"))
        if len(real_paths) != len(fake_paths):
            min_len = min(len(real_paths), len(fake_paths))
            real_paths = real_paths[:min_len]
            fake_paths = fake_paths[:min_len]

        distances = []
        for rp, fp in zip(real_paths, fake_paths):
            img0 = lpips.im2tensor(lpips.load_image(str(rp))).to(loss_fn.device)
            img1 = lpips.im2tensor(lpips.load_image(str(fp))).to(loss_fn.device)
            if img0.shape != img1.shape:
                img1 = torch.nn.functional.interpolate(img1, size=img0.shape[2:], mode="bilinear")
            d = loss_fn(img0, img1)
            distances.append(d.item())

        return float(np.mean(distances))
    except ImportError:
        raise ImportError("lpips is required. pip install lpips")


def evaluate_detection(
    train_dir: str,
    val_dir: str,
    model_type: str = "yolov8m.pt",
    epochs: int = 50,
    image_size: int = 640,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> dict:
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError("ultralytics is required. pip install ultralytics")

    model = YOLO(model_type)

    results = model.train(
        data=_create_yolo_yaml(train_dir, val_dir),
        epochs=epochs,
        imgsz=image_size,
        conf=conf_threshold,
        iou=iou_threshold,
        device="cuda" if __import__("torch").cuda.is_available() else "cpu",
        verbose=False,
    )

    metrics = results.results_dict
    return {
        "mAP50": float(metrics.get("metrics/mAP50(B)", 0)),
        "mAP50_95": float(metrics.get("metrics/mAP50-95(B)", 0)),
        "precision": float(metrics.get("metrics/precision(B)", 0)),
        "recall": float(metrics.get("metrics/recall(B)", 0)),
    }


def _create_yolo_yaml(train_dir: str, val_dir: str) -> str:
    import yaml
    import tempfile
    config = {
        "train": train_dir,
        "val": val_dir,
        "nc": 1,
        "names": ["threat"],
    }
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    yaml.dump(config, tmp)
    tmp.close()
    return tmp.name


class DetectionEvaluator:
    def __init__(self, model_type: str = "yolov8m.pt"):
        self.model_type = model_type

    def evaluate(self, real_dir: str, synth_dir: str, val_real_dir: str) -> dict:
        results_synth = evaluate_detection(
            train_dir=synth_dir,
            val_dir=val_real_dir,
            model_type=self.model_type,
        )
        results_real = evaluate_detection(
            train_dir=real_dir,
            val_dir=val_real_dir,
            model_type=self.model_type,
        )
        return {
            "synth_only": results_synth,
            "real_only": results_real,
            "domain_gap": {
                k: results_real.get(k, 0) - results_synth.get(k, 0)
                for k in results_real
            },
        }
