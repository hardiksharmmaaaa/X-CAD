#!/usr/bin/env python3
"""
X-CLAD v2 — Interactive Synthetic X-ray Threat Insertion Demo

A Gradio interface for inserting threat objects into real X-ray
baggage scans using the X-CLAD v2 pipeline (FLUX.1 Fill / SD 3.5).

Usage:
    python gradio_app.py --config config.yaml
    python gradio_app.py --model black-forest-labs/FLUX.1-Fill-dev --share
"""

import argparse
import yaml
from pathlib import Path
from PIL import Image
import gradio as gr
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import XRayInpainter


def parse_args():
    parser = argparse.ArgumentParser(description="X-CLAD v2 Gradio Demo")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to config YAML")
    parser.add_argument("--model", type=str, default=None,
                        help="Override model ID from config")
    parser.add_argument("--share", action="store_true",
                        help="Create a public Gradio link")
    parser.add_argument("--port", type=int, default=7860,
                        help="Gradio server port")
    return parser.parse_args()


def load_config(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)


def build_pipeline(cfg: dict, model_override: str = None):
    model_cfg = cfg["pipeline"]["model"]
    model_id = model_override or model_cfg["model_id"]
    return XRayInpainter(
        model_id=model_id,
        device=model_cfg.get("device", "cuda"),
        dtype=model_cfg.get("dtype", "auto"),
        enable_cpu_offload=model_cfg.get("enable_cpu_offload", True),
        lora_weights=model_cfg.get("lora_weights"),
    )


def run_pipeline(
    background,
    threat_prompt,
    x1, y1, x2, y2,
    strength,
    feather,
    steps,
    guidance,
    use_car,
    use_bom,
):
    if background is None:
        return None, "Please upload a background image."

    box_coords = [x1, y1, x2, y2]
    try:
        result = inpainter(
            background=background,
            threat_prompt=threat_prompt,
            box_coords=box_coords,
            strength=strength,
            steps=steps,
            guidance=guidance,
            feather_px=feather,
            use_car=use_car,
            use_bom=use_bom,
        )
        return result.image, "Done. Refined bbox: " + str(result.refined_bbox)
    except Exception as e:
        return None, f"Error: {e}"


args = parse_args()
cfg = load_config(args.config)
inpainter = build_pipeline(cfg, args.model)
feather_default = cfg["pipeline"]["composite"].get("feather_px", 25)
inpaint_cfg = cfg["pipeline"]["inpaint"]
car_cfg = cfg["pipeline"]["car"]
bom_cfg = cfg["pipeline"]["bom"]

with gr.Blocks(title="X-CLAD v2 — Synthetic X-ray Threat Insertion") as demo:
    gr.Markdown(
        f"""
        # X-CLAD v2 — Synthetic X-ray Threat Insertion
        **Backend:** {inpainter.model_id}  
        Insert threat objects (knife, bomb, tools, etc.) into real baggage X-ray scans
        using diffusion inpainting with Cross-Attention Refinement (CAR) and
        Background Occlusion Modeling (BOM).
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            bg_input = gr.Image(type="pil", label="Upload Background X-ray", height=400)

            with gr.Accordion("Threat Settings", open=True):
                threat_prompt = gr.Textbox(
                    value="knife",
                    label="Threat Object",
                    info="Describe the object (e.g., 'folding knife', 'pipe bomb', 'scissors')",
                )
                strength = gr.Slider(
                    minimum=0.2, maximum=1.0, value=inpaint_cfg.get("strength", 0.6),
                    step=0.05, label="Inpaint Strength",
                    info="Lower = subtle edit, higher = full replacement",
                )

            with gr.Accordion("Bounding Box (original image coords)", open=True):
                x1 = gr.Slider(minimum=0, maximum=4000, value=200, step=1, label="X1")
                y1 = gr.Slider(minimum=0, maximum=4000, value=200, step=1, label="Y1")
                x2 = gr.Slider(minimum=0, maximum=4000, value=600, step=1, label="X2")
                y2 = gr.Slider(minimum=0, maximum=4000, value=500, step=1, label="Y2")

            with gr.Accordion("Pipeline Settings", open=False):
                feather = gr.Slider(
                    minimum=5, maximum=60, value=feather_default,
                    step=1, label="Feather (px)",
                )
                steps = gr.Slider(
                    minimum=10, maximum=80, value=inpaint_cfg.get("num_inference_steps", 40),
                    step=1, label="Inference Steps",
                )
                guidance = gr.Slider(
                    minimum=1.0, maximum=20.0, value=inpaint_cfg.get("guidance_scale", 7.5),
                    step=0.5, label="Guidance Scale",
                )
                use_car = gr.Checkbox(
                    value=car_cfg.get("enabled", True),
                    label="Cross-Attention Refinement (CAR)",
                )
                use_bom = gr.Checkbox(
                    value=bom_cfg.get("enabled", True),
                    label="Background Occlusion Modeling (BOM)",
                )

            submit_btn = gr.Button("Generate", variant="primary")

        with gr.Column(scale=1):
            output = gr.Image(type="pil", label="Synthetic X-ray Output", height=400)
            status = gr.Textbox(label="Status", interactive=False)

    submit_btn.click(
        fn=run_pipeline,
        inputs=[
            bg_input, threat_prompt,
            x1, y1, x2, y2,
            strength, feather, steps, guidance,
            use_car, use_bom,
        ],
        outputs=[output, status],
    )

    gr.Markdown(
        """
        ### Tips
        - **Strength 0.4-0.6** for subtle, structure-preserving edits
        - **Strength 0.8+** when the object needs to look completely distinct
        - **Feather 15-30** for most images; increase for larger boxes
        - **CAR** refines the bounding box automatically using the model's attention
        - **BOM** makes inserted threats look partially occluded by other bag contents
        - Enable **BOM** for ~30-50% of training samples to improve realism
        """
    )

demo.launch(share=args.share, server_port=args.port)
