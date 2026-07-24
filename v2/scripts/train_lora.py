#!/usr/bin/env python3
"""
LoRA fine-tuning script for X-CLAD v2.

Fine-tunes FLUX.1 Fill or SD 3.5 Large on real X-ray data
to adapt the model to the security X-ray domain.

Usage:
    python scripts/train_lora.py \
        --base_model black-forest-labs/FLUX.1-Fill-dev \
        --data_dir /path/to/xray_images/ \
        --output_dir ./lora_checkpoints/ \
        --epochs 10 \
        --batch_size 2
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.lora_train import train_lora


def main():
    parser = argparse.ArgumentParser(description="X-CLAD v2 LoRA Fine-Tuning")
    parser.add_argument("--base_model", type=str, default="black-forest-labs/FLUX.1-Fill-dev",
                        help="Base model to fine-tune")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory of X-ray training images")
    parser.add_argument("--output_dir", type=str, default="./lora_checkpoints",
                        help="Output directory for LoRA weights")
    parser.add_argument("--rank", type=int, default=64,
                        help="LoRA rank")
    parser.add_argument("--alpha", type=int, default=128,
                        help="LoRA alpha")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="LoRA dropout")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Batch size per GPU")
    parser.add_argument("--epochs", type=int, default=10,
                        help="Number of training epochs")
    parser.add_argument("--grad_accum", type=int, default=4,
                        help="Gradient accumulation steps")
    parser.add_argument("--mixed_precision", type=str, default="bf16",
                        choices=["fp16", "bf16", "no"],
                        help="Mixed precision mode")
    parser.add_argument("--save_steps", type=int, default=500,
                        help="Save checkpoint every N steps")
    parser.add_argument("--image_size", type=int, default=1024,
                        help="Training image resolution")

    args = parser.parse_args()

    final_path = train_lora(
        base_model=args.base_model,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        lora_rank=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_epochs=args.epochs,
        mixed_precision=args.mixed_precision,
        save_steps=args.save_steps,
        image_size=args.image_size,
    )

    print(f"\nTraining complete. LoRA weights saved to: {final_path}")


if __name__ == "__main__":
    main()
