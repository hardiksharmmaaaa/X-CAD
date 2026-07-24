import os
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from accelerate import Accelerator
from diffusers.optimization import get_scheduler
from diffusers import FluxFillPipeline, StableDiffusion3InpaintPipeline
from diffusers.loaders import FluxLoraLoaderMixin
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from torchvision import transforms
from tqdm import tqdm
from .xray_dataset import XRayDataset


def train_lora(
    base_model: str = "black-forest-labs/FLUX.1-Fill-dev",
    data_dir: str = "./data",
    output_dir: str = "./lora_checkpoints",
    lora_rank: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.1,
    target_modules: list = None,
    learning_rate: float = 1e-4,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    num_epochs: int = 10,
    mixed_precision: str = "bf16",
    save_steps: int = 500,
    logging_steps: int = 25,
    max_grad_norm: float = 1.0,
    lr_scheduler: str = "cosine",
    warmup_steps: int = 100,
    image_size: int = 1024,
):
    if target_modules is None:
        target_modules = ["to_q", "to_k", "to_v", "to_out.0"]

    accelerator = Accelerator(
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=gradient_accumulation_steps,
        log_with="tensorboard",
        project_dir=output_dir,
    )

    if "FLUX" in base_model:
        pipe = FluxFillPipeline.from_pretrained(
            base_model, torch_dtype=torch.bfloat16
        ).to(accelerator.device)
    elif "stable-diffusion-3.5" in base_model:
        pipe = StableDiffusion3InpaintPipeline.from_pretrained(
            base_model, torch_dtype=torch.bfloat16
        ).to(accelerator.device)
    else:
        raise ValueError(f"Unsupported base model: {base_model}")

    transformer = pipe.transformer

    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="FEATURE_EXTRACTION",
    )

    transformer = get_peft_model(transformer, lora_config)
    transformer.print_trainable_parameters()

    dataset = XRayDataset(
        data_dir=data_dir,
        image_size=image_size,
    )

    def collate_fn(batch):
        pixel_values = torch.stack([b["pixel_values"] for b in batch])
        image_paths = [b["image_path"] for b in batch]
        return {"pixel_values": pixel_values, "image_paths": image_paths}

    train_dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
    )

    optimizer = torch.optim.AdamW(
        transformer.parameters(),
        lr=learning_rate,
    )

    lr_scheduler_obj = get_scheduler(
        lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=len(train_dataloader) * num_epochs // gradient_accumulation_steps,
    )

    transformer, optimizer, train_dataloader, lr_scheduler_obj = accelerator.prepare(
        transformer, optimizer, train_dataloader, lr_scheduler_obj
    )

    os.makedirs(output_dir, exist_ok=True)
    global_step = 0

    for epoch in range(num_epochs):
        transformer.train()
        total_loss = 0.0

        progress_bar = tqdm(
            train_dataloader,
            desc=f"Epoch {epoch+1}/{num_epochs}",
            disable=not accelerator.is_local_main_process,
        )

        for step, batch in enumerate(progress_bar):
            with accelerator.accumulate(transformer):
                pixel_values = batch["pixel_values"].to(accelerator.device, dtype=torch.bfloat16)

                noise = torch.randn_like(pixel_values)
                timesteps = torch.randint(
                    0, pipe.scheduler.config.num_train_timesteps,
                    (pixel_values.shape[0],), device=accelerator.device
                ).long()

                noisy_latents = pipe.scheduler.add_noise(pixel_values, noise, timesteps)

                model_pred = transformer(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=None,
                ).sample

                loss = torch.nn.functional.mse_loss(model_pred.float(), noise.float())

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(transformer.parameters(), max_grad_norm)
                optimizer.step()
                lr_scheduler_obj.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1

            total_loss += loss.detach().float()
            progress_bar.set_postfix({"loss": loss.detach().float().item()})

            if accelerator.is_main_process and global_step % logging_steps == 0:
                avg_loss = total_loss / (step + 1)
                accelerator.log({"train_loss": avg_loss, "lr": optimizer.param_groups[0]["lr"]}, step=global_step)

            if accelerator.is_main_process and global_step % save_steps == 0:
                unwrapped = accelerator.unwrap_model(transformer)
                state_dict = get_peft_model_state_dict(unwrapped)
                save_path = os.path.join(output_dir, f"checkpoint-{global_step}")
                os.makedirs(save_path, exist_ok=True)
                torch.save(state_dict, os.path.join(save_path, "pytorch_lora_weights.safetensors"))
                accelerator.print(f"Saved checkpoint to {save_path}")

        epoch_loss = total_loss / len(train_dataloader)
        accelerator.print(f"Epoch {epoch+1} average loss: {epoch_loss:.4f}")

    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(transformer)
        state_dict = get_peft_model_state_dict(unwrapped)
        final_path = os.path.join(output_dir, "pytorch_lora_weights.safetensors")
        torch.save(state_dict, final_path)
        accelerator.print(f"Training complete. Final weights saved to {final_path}")

    accelerator.end_training()
    return final_path
