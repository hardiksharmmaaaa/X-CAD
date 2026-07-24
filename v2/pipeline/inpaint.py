import torch
from PIL import Image
from dataclasses import dataclass, field
from typing import Optional
from diffusers import (
    FluxFillPipeline,
    StableDiffusion3InpaintPipeline,
    StableDiffusionXLInpaintPipeline,
)
from .car import CrossAttentionRefinement
from .bom import BackgroundOcclusionModeling
from .style_match import match_style_to_background
from .composite import make_feathered_mask, composite_back


@dataclass
class InpaintResult:
    image: Image.Image
    refined_bbox: Optional[list[int]] = None
    refined_mask: Optional[Image.Image] = None
    original_size: tuple = None


BACKEND_REGISTRY = {
    "black-forest-labs/FLUX.1-Fill-dev": {
        "pipeline_class": FluxFillPipeline,
        "dtype_map": {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32},
        "default_dtype": "bfloat16",
        "supports_car": True,
        "supports_bom": True,
    },
    "stabilityai/stable-diffusion-3.5-large": {
        "pipeline_class": StableDiffusion3InpaintPipeline,
        "dtype_map": {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32},
        "default_dtype": "bfloat16",
        "supports_car": True,
        "supports_bom": True,
    },
    "diffusers/stable-diffusion-xl-1.0-inpainting-0.1": {
        "pipeline_class": StableDiffusionXLInpaintPipeline,
        "dtype_map": {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32},
        "default_dtype": "float16",
        "supports_car": False,
        "supports_bom": False,
    },
}


class XRayInpainter:
    def __init__(
        self,
        model_id: str = "black-forest-labs/FLUX.1-Fill-dev",
        device: str = "cuda",
        dtype: str = "auto",
        enable_cpu_offload: bool = True,
        lora_weights: Optional[str] = None,
    ):
        if model_id not in BACKEND_REGISTRY:
            available = list(BACKEND_REGISTRY.keys())
            raise ValueError(f"Unknown model_id '{model_id}'. Available: {available}")

        info = BACKEND_REGISTRY[model_id]
        pipe_cls = info["pipeline_class"]

        if dtype == "auto":
            dtype = info["default_dtype"]
        torch_dtype = info["dtype_map"][dtype]

        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.torch_dtype = torch_dtype
        self.supports_car = info["supports_car"]
        self.supports_bom = info["supports_bom"]

        pipe = pipe_cls.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            safety_checker=None,
        )

        if enable_cpu_offload and hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to(device)

        self.pipe = pipe
        self.vae_scale_factor = getattr(pipe, "vae_scale_factor", 8)

        self.car = None
        self.bom = None

        if lora_weights:
            self.load_lora(lora_weights)

    def load_lora(self, lora_path: str, adapter_name: str = "xray_lora"):
        self.pipe.load_lora_weights(lora_path, adapter_name=adapter_name)
        self.pipe.set_adapters([adapter_name])

    def unload_lora(self):
        self.pipe.unload_lora_weights()

    def _make_work_image(self, bg: Image.Image, work_size: tuple, box_coords: list[int]):
        orig_size = bg.size
        bg_work = bg.resize(work_size, Image.LANCZOS)
        sx = work_size[0] / orig_size[0]
        sy = work_size[1] / orig_size[1]
        box_work = [
            int(box_coords[0] * sx),
            int(box_coords[1] * sy),
            int(box_coords[2] * sx),
            int(box_coords[3] * sy),
        ]
        return bg_work, box_work, orig_size

    def _build_xray_prompt(self, threat_prompt: str) -> str:
        return (
            f"airport security X-ray baggage scan, clearly visible {threat_prompt}, "
            f"pseudo-color X-ray, dual-energy material differentiation, "
            f"organic orange, inorganic blue/green, dense metal black, "
            f"realistic scanner artifact, high contrast, sharp edges"
        )

    @torch.inference_mode()
    def _run_sdxl(self, bg_work, mask, prompt, neg_prompt, strength, steps, guidance):
        return self.pipe(
            prompt=prompt,
            negative_prompt=neg_prompt,
            image=bg_work,
            mask_image=mask,
            num_inference_steps=steps,
            guidance_scale=guidance,
            strength=strength,
        ).images[0]

    @torch.inference_mode()
    def _run_flux(self, bg_work, mask, prompt, steps, guidance, max_seq_len):
        kwargs = dict(
            prompt=prompt,
            image=bg_work,
            mask_image=mask,
            height=bg_work.height,
            width=bg_work.width,
            guidance_scale=guidance,
            num_inference_steps=steps,
            max_sequence_length=max_seq_len,
        )
        result = self.pipe(**kwargs).images[0]
        return result

    @torch.inference_mode()
    def _run_sd3(self, bg_work, mask, prompt, neg_prompt, steps, guidance):
        return self.pipe(
            prompt=prompt,
            negative_prompt=neg_prompt,
            image=bg_work,
            mask_image=mask,
            num_inference_steps=steps,
            guidance_scale=guidance,
            strength=0.95,
        ).images[0]

    def _run_inpainting(self, bg_work, mask, prompt, neg_prompt, strength, steps, guidance, max_seq_len):
        if "FLUX" in self.model_id:
            return self._run_flux(bg_work, mask, prompt, steps, guidance, max_seq_len)
        elif "stable-diffusion-3.5" in self.model_id:
            return self._run_sd3(bg_work, mask, prompt, neg_prompt, steps, guidance)
        else:
            return self._run_sdxl(bg_work, mask, prompt, neg_prompt, strength, steps, guidance)

    def __call__(
        self,
        background: Image.Image,
        threat_prompt: str = "knife",
        box_coords: Optional[list[int]] = None,
        strength: float = 0.6,
        steps: int = 40,
        guidance: float = 7.5,
        max_sequence_length: int = 512,
        feather_px: int = 25,
        use_car: bool = True,
        use_bom: bool = True,
        neg_prompt: Optional[str] = None,
    ) -> InpaintResult:
        if background is None:
            raise ValueError("background image is required")
        bg = background.convert("RGB")
        orig_size = bg.size

        work_size = (1024, 1024)
        bg_work, box_work, _ = self._make_work_image(bg, work_size, box_coords)

        if use_car and self.supports_car:
            if self.car is None:
                self.car = CrossAttentionRefinement()
        if use_bom and self.supports_bom:
            if self.bom is None:
                self.bom = BackgroundOcclusionModeling()

        hard_mask, soft_mask = make_feathered_mask(work_size, box_work, feather_px)
        prompt = self._build_xray_prompt(threat_prompt)
        if neg_prompt is None:
            neg_prompt = "natural photo, color photograph, blurry, low quality, deformed, cartoon, painting, illustration, text, watermark, grayscale washed out"

        generated = self._run_inpainting(
            bg_work, hard_mask, prompt, neg_prompt,
            strength, steps, guidance, max_sequence_length,
        )

        x1, y1, x2, y2 = box_work
        pad = int(feather_px * 2)
        cx1 = max(0, x1 - pad)
        cy1 = max(0, y1 - pad)
        cx2 = min(work_size[0], x2 + pad)
        cy2 = min(work_size[1], y2 + pad)

        threat_crop = generated.crop((cx1, cy1, cx2, cy2))
        bg_crop = bg_work.crop((cx1, cy1, cx2, cy2))
        matched_crop = match_style_to_background(threat_crop, bg_crop)

        result_matched = generated.copy()
        result_matched.paste(matched_crop, (cx1, cy1))

        final = composite_back(bg_work, result_matched, box_work, feather_px)
        final = final.resize(orig_size, Image.LANCZOS)

        refined_bbox = None
        refined_mask = None
        if use_car and self.supports_car and self.car is not None:
            try:
                car_result = self.car.refine(final, box_coords, threat_prompt)
                refined_bbox = car_result.get("refined_bbox", box_coords)
                refined_mask = car_result.get("refined_mask")
            except Exception:
                refined_bbox = box_coords

        if use_bom and self.supports_bom and self.bom is not None:
            try:
                final = self.bom.apply(final, box_work, bg_work)
            except Exception:
                pass

        return InpaintResult(
            image=final,
            refined_bbox=refined_bbox,
            refined_mask=refined_mask,
            original_size=orig_size,
        )
