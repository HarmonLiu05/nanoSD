"""Train the nano conditional U-Net on the 64-image Pokemon caption subset.

This script is the standalone version of `04_pokemon_overfit_train.ipynb`.
It freezes SD v1.5 VAE and CLIP text encoder, precomputes latents/text
embeddings for the local Pokemon dataset, then trains only NanoConditionalUNet.

Example:
    python train_pokemon64.py --train-steps 5000 --batch-size 4
    python train_pokemon64.py --resume --train-steps 10000 --sample-after
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPTextModel, CLIPTokenizer

from nano_unet import NanoConditionalUNet, count_trainable_parameters


@dataclass
class TrainConfig:
    model_id: str
    dataset_dir: Path
    output_dir: Path
    checkpoint_path: Path
    num_images: int
    image_size: int
    batch_size: int
    base_channels: int
    attention_levels: Optional[Tuple[int, ...]]
    attention_heads: int
    attention_head_dim: int
    transformer_depth: int
    epochs: int | None
    train_steps: int
    learning_rate: float
    max_grad_norm: float
    condition_dropout_prob: float
    print_every: int
    save_every: int
    sample_every: int
    inference_steps: int
    prompt: str
    seed: int
    resume: bool
    sample_after: bool
    cpu: bool


class PokemonCaptionDataset(Dataset):
    """Local image-caption dataset exported as images/*.jpg + metadata.jsonl."""

    def __init__(self, root_dir: Path, image_size: int, max_items: int):
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        metadata_path = self.root_dir / "metadata.jsonl"
        if not metadata_path.exists():
            raise FileNotFoundError(f"missing metadata file: {metadata_path}")

        self.items: List[Dict[str, Any]] = []
        with metadata_path.open("r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                self.items.append(item)
                if len(self.items) >= max_items:
                    break

        if not self.items:
            raise RuntimeError(f"no examples found in {metadata_path}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        item = self.items[index]
        image = Image.open(self.root_dir / item["file_name"]).convert("RGB")
        pixel_values = pil_to_sd_tensor(image, self.image_size)
        return {
            "pixel_values": pixel_values,
            "caption": item["text"],
            "file_name": item["file_name"],
        }


def parse_attention_levels(value: str) -> Optional[Tuple[int, ...]]:
    """Parse --attention-levels into NanoConditionalUNet's attention_levels argument.

    Accepted values:
        auto: use NanoConditionalUNet default, usually all lower-resolution levels
        none: disable down/up SpatialTransformer blocks, keep only the middle attention block
        1,2: enable attention on explicit U-Net resolution levels
    """
    normalized = value.strip().lower()
    if normalized == "auto":
        return None
    if normalized in {"none", "off", ""}:
        return ()

    levels: List[int] = []
    for item in normalized.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            level = int(item)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                "--attention-levels must be 'auto', 'none', or comma-separated integers like '1,2'"
            ) from exc
        if level < 0:
            raise argparse.ArgumentTypeError("--attention-levels values must be >= 0")
        levels.append(level)

    if not levels:
        return ()
    return tuple(levels)


def parse_args() -> TrainConfig:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Train NanoConditionalUNet on 833 Pokemon caption images."
    )
    parser.add_argument("--model-id", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    parser.add_argument("--dataset-dir", type=Path, default=root / "data" / "hf_pokemon_captions_833")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs" / "pokemon833_script-test")
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=root / "checkpoints" / "pokemon833_attention_unet-test.pt",
    )
    parser.add_argument("--num-images", type=int, default=833)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument(
        "--attention-levels",
        type=parse_attention_levels,
        default=None,
        help="U-Net resolution levels that use down/up attention. Use 'auto', 'none', or e.g. '1,2'.",
    )
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--attention-head-dim", type=int, default=32)
    parser.add_argument("--transformer-depth", type=int, default=2)
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Train by full dataset epochs. If set, this overrides --train-steps.",
    )
    parser.add_argument("--train-steps", type=int, default=8000)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--condition-dropout-prob", type=float, default=0.1)
    parser.add_argument("--print-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--sample-every", type=int, default=500)
    parser.add_argument("--inference-steps", type=int, default=50)
    parser.add_argument("--prompt", default="a drawing of a green pokemon with red eyes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sample-after", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    return TrainConfig(**vars(args))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pil_to_sd_tensor(image: Image.Image, image_size: int) -> torch.Tensor:
    """Convert a PIL image to VAE input tensor in [-1, 1], shape [3, H, W]."""
    image = image.convert("RGB").resize((image_size, image_size), Image.Resampling.LANCZOS)
    array = np.asarray(image).astype("float32") / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    return tensor * 2.0 - 1.0


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    tensor = tensor.detach().float().cpu().clamp(0, 1)
    array = tensor.permute(1, 2, 0).numpy()
    array = (array * 255).round().astype("uint8")
    return Image.fromarray(array)


def collate_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch], dim=0),
        "caption": [item["caption"] for item in batch],
        "file_name": [item["file_name"] for item in batch],
    }


def freeze(module: torch.nn.Module) -> torch.nn.Module:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


def show_cuda_memory(label: str, device: torch.device) -> None:
    if device.type != "cuda":
        return
    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    print(f"{label}: allocated={allocated:.2f} GB, reserved={reserved:.2f} GB")


def load_components(
    config: TrainConfig,
    device: torch.device,
    vae_dtype: torch.dtype,
) -> Tuple[CLIPTokenizer, CLIPTextModel, AutoencoderKL, DDPMScheduler]:
    print("loading tokenizer / CLIP text encoder / VAE")
    tokenizer = CLIPTokenizer.from_pretrained(config.model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        config.model_id,
        subfolder="text_encoder",
        torch_dtype=vae_dtype,
        use_safetensors=True,
    )
    vae = AutoencoderKL.from_pretrained(
        config.model_id,
        subfolder="vae",
        torch_dtype=vae_dtype,
        use_safetensors=True,
    )
    scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        prediction_type="epsilon",
    )
    return tokenizer, freeze(text_encoder).to(device), freeze(vae).to(device), scheduler


def encode_images_to_latents(
    pixel_values: torch.Tensor,
    vae: AutoencoderKL,
    device: torch.device,
    vae_dtype: torch.dtype,
) -> torch.Tensor:
    pixel_values = pixel_values.to(device=device, dtype=vae_dtype)
    with torch.no_grad():
        latents = vae.encode(pixel_values).latent_dist.sample()
        latents = latents * vae.config.scaling_factor
    return latents.float()


def encode_prompts(
    prompts: List[str],
    tokenizer: CLIPTokenizer,
    text_encoder: CLIPTextModel,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    text_inputs = tokenizer(
        prompts,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = text_inputs.input_ids.to(device)
    attention_mask = text_inputs.attention_mask.to(device)
    with torch.no_grad():
        text_embeddings = text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state
    return text_embeddings.float(), attention_mask


def precompute_training_cache(
    dataset: PokemonCaptionDataset,
    tokenizer: CLIPTokenizer,
    text_encoder: CLIPTextModel,
    vae: AutoencoderKL,
    device: torch.device,
    vae_dtype: torch.dtype,
) -> Dict[str, Any]:
    print(f"precomputing cache for {len(dataset)} images")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_batch)
    all_latents: List[torch.Tensor] = []
    all_text_embeddings: List[torch.Tensor] = []
    all_attention_masks: List[torch.Tensor] = []
    captions: List[str] = []
    file_names: List[str] = []

    for index, batch in enumerate(loader, start=1):
        latents = encode_images_to_latents(batch["pixel_values"], vae, device, vae_dtype)
        text_embeddings, attention_mask = encode_prompts(
            batch["caption"],
            tokenizer,
            text_encoder,
            device,
        )
        all_latents.append(latents.cpu())
        all_text_embeddings.append(text_embeddings.cpu())
        all_attention_masks.append(attention_mask.cpu())
        captions.extend(batch["caption"])
        file_names.extend(batch["file_name"])
        if index == 1 or index % 16 == 0 or index == len(dataset):
            print(f"  cached {index}/{len(dataset)}")

    return {
        "latents": torch.cat(all_latents, dim=0),
        "text_embeddings": torch.cat(all_text_embeddings, dim=0),
        "attention_mask": torch.cat(all_attention_masks, dim=0),
        "captions": captions,
        "file_names": file_names,
    }


def create_unet(config: TrainConfig, text_dim: int, device: torch.device) -> NanoConditionalUNet:
    unet = NanoConditionalUNet(
        in_channels=4,
        out_channels=4,
        base_channels=config.base_channels,
        text_dim=text_dim,
        time_dim=128,
        channel_mults=(1, 2, 4),
        num_res_blocks=1,
        attention_levels=config.attention_levels,
        attention_heads=config.attention_heads,
        attention_head_dim=config.attention_head_dim,
        transformer_depth=config.transformer_depth,
    ).to(device=device, dtype=torch.float32)
    print("trainable U-Net parameters:", f"{count_trainable_parameters(unet):,}")
    print(
        "attention config:",
        f"levels={unet.attention_levels}",
        f"heads={unet.attention_heads}",
        f"head_dim={unet.attention_head_dim}",
        f"depth={unet.transformer_depth}",
    )
    return unet


def compute_total_train_steps(config: TrainConfig, dataset_size: int) -> int:
    """Return the target global step count for step mode or epoch mode."""
    if config.epochs is None:
        return config.train_steps
    if config.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if dataset_size < 1:
        raise ValueError("dataset_size must be at least 1")
    steps_per_epoch = math.ceil(dataset_size / config.batch_size)
    return config.epochs * steps_per_epoch


def build_epoch_batches(
    dataset_size: int,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> List[torch.Tensor]:
    """Build shuffled index batches that cover the dataset exactly once."""
    if dataset_size < 1:
        raise ValueError("dataset_size must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    indices = torch.randperm(dataset_size, generator=generator)
    return [batch.to(device=device) for batch in indices.split(batch_size)]


def pick_batch_by_indices(
    cache: Dict[str, Any],
    indices: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    indices = indices.to(device="cpu", dtype=torch.long)
    latents = cache["latents"][indices].to(device=device, dtype=torch.float32)
    text_embeddings = cache["text_embeddings"][indices].to(device=device, dtype=torch.float32)
    attention_mask = cache["attention_mask"][indices].to(device=device)
    captions = [cache["captions"][int(i)] for i in indices]
    return latents, text_embeddings, attention_mask, captions


def pick_training_batch(
    cache: Dict[str, Any],
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    n = cache["latents"].shape[0]
    indices = torch.randint(0, n, (batch_size,))
    return pick_batch_by_indices(cache, indices, device)


def maybe_drop_condition(
    text_embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
    empty_text_embeddings: torch.Tensor,
    empty_attention_mask: torch.Tensor,
    probability: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if random.random() >= probability:
        return text_embeddings, attention_mask
    empty_text = empty_text_embeddings.repeat(text_embeddings.shape[0], 1, 1).to(
        device=device,
        dtype=torch.float32,
    )
    empty_mask = empty_attention_mask.repeat(attention_mask.shape[0], 1).to(device=device)
    return empty_text, empty_mask


def train_one_step(
    unet: NanoConditionalUNet,
    optimizer: torch.optim.Optimizer,
    scheduler: DDPMScheduler,
    latents: torch.Tensor,
    text_embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
    captions: List[str],
    empty_text_embeddings: torch.Tensor,
    empty_attention_mask: torch.Tensor,
    config: TrainConfig,
    device: torch.device,
) -> Dict[str, Any]:
    unet.train()
    text_embeddings, attention_mask = maybe_drop_condition(
        text_embeddings,
        attention_mask,
        empty_text_embeddings,
        empty_attention_mask,
        config.condition_dropout_prob,
        device,
    )
    noise = torch.randn_like(latents)
    timesteps = torch.randint(
        0,
        scheduler.config.num_train_timesteps,
        (latents.shape[0],),
        device=device,
        dtype=torch.long,
    )
    noisy_latents = scheduler.add_noise(latents, noise, timesteps)
    pred_noise = unet(noisy_latents, timesteps, text_embeddings, attention_mask=attention_mask)
    loss = F.mse_loss(pred_noise, noise)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(unet.parameters(), config.max_grad_norm)
    optimizer.step()

    return {
        "loss": float(loss.detach().cpu()),
        "grad_norm": float(grad_norm.detach().cpu()),
        "caption": captions[0],
        "batch_size": int(latents.shape[0]),
    }


def train_random_step(
    unet: NanoConditionalUNet,
    optimizer: torch.optim.Optimizer,
    scheduler: DDPMScheduler,
    cache: Dict[str, Any],
    empty_text_embeddings: torch.Tensor,
    empty_attention_mask: torch.Tensor,
    config: TrainConfig,
    device: torch.device,
) -> Dict[str, Any]:
    latents, text_embeddings, attention_mask, captions = pick_training_batch(
        cache,
        config.batch_size,
        device,
    )
    return train_one_step(
        unet,
        optimizer,
        scheduler,
        latents,
        text_embeddings,
        attention_mask,
        captions,
        empty_text_embeddings,
        empty_attention_mask,
        config,
        device,
    )


def save_checkpoint(
    path: Path,
    unet: NanoConditionalUNet,
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    step: int,
    loss_history: List[float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "loss_history": loss_history,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()},
        "model_config": {
            "in_channels": 4,
            "out_channels": 4,
            "base_channels": config.base_channels,
            "text_dim": unet.text_dim,
            "time_dim": 128,
            "channel_mults": (1, 2, 4),
            "num_res_blocks": 1,
            "attention_levels": unet.attention_levels,
            "attention_heads": unet.attention_heads,
            "attention_head_dim": unet.attention_head_dim,
            "transformer_depth": unet.transformer_depth,
            "image_size": config.image_size,
        },
        "unet": unet.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    torch.save(payload, path)
    print(f"saved checkpoint at step {step}: {path}")


def load_checkpoint(
    path: Path,
    unet: NanoConditionalUNet,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[int, List[float]]:
    if not path.exists():
        print("resume requested but checkpoint not found:", path)
        return 0, []
    payload = torch.load(path, map_location=device)
    try:
        unet.load_state_dict(payload["unet"])
    except RuntimeError as exc:
        saved_model_config = payload.get("model_config", {})
        current_model_config = {
            "base_channels": unet.base_channels,
            "text_dim": unet.text_dim,
            "time_dim": unet.time_dim,
            "channel_mults": unet.channel_mults,
            "attention_levels": unet.attention_levels,
            "attention_heads": unet.attention_heads,
            "attention_head_dim": unet.attention_head_dim,
            "transformer_depth": unet.transformer_depth,
        }
        raise RuntimeError(
            "Checkpoint is not compatible with the current NanoConditionalUNet. "
            "If this is an old non-attention checkpoint, train from scratch without --resume, "
            "or pass the same attention/base-channel settings used by the checkpoint. "
            f"saved_model_config={saved_model_config}; current_model_config={current_model_config}"
        ) from exc
    if "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    step = int(payload.get("step", 0))
    loss_history = list(payload.get("loss_history", []))
    print(f"loaded checkpoint from step {step}: {path}")
    return step, loss_history


def make_inference_scheduler() -> DDIMScheduler:
    return DDIMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        prediction_type="epsilon",
        clip_sample=False,
        set_alpha_to_one=False,
    )


def decode_latents(
    latents: torch.Tensor,
    vae: AutoencoderKL,
    device: torch.device,
    vae_dtype: torch.dtype,
) -> List[Image.Image]:
    with torch.no_grad():
        decoded = vae.decode(latents.to(device=device, dtype=vae_dtype) / vae.config.scaling_factor).sample
    decoded = (decoded / 2.0 + 0.5).clamp(0, 1)
    return [tensor_to_pil(item) for item in decoded]


def generate_sample(
    prompt: str,
    unet: NanoConditionalUNet,
    tokenizer: CLIPTokenizer,
    text_encoder: CLIPTextModel,
    vae: AutoencoderKL,
    config: TrainConfig,
    device: torch.device,
    vae_dtype: torch.dtype,
    step: int,
) -> Path:
    print(f"sampling prompt: {prompt}")
    unet.eval()
    scheduler = make_inference_scheduler()
    scheduler.set_timesteps(config.inference_steps, device=device)
    generator = torch.Generator(device=device).manual_seed(config.seed + step)

    text_embeddings, attention_mask = encode_prompts([prompt], tokenizer, text_encoder, device)
    text_embeddings = text_embeddings.to(device=device, dtype=torch.float32)
    attention_mask = attention_mask.to(device=device)

    latents = torch.randn(
        1,
        4,
        config.image_size // 8,
        config.image_size // 8,
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    with torch.no_grad():
        for timestep in scheduler.timesteps:
            timestep_batch = timestep.reshape(1).to(device=device, dtype=torch.long)
            pred_noise = unet(latents, timestep_batch, text_embeddings, attention_mask=attention_mask)
            latents = scheduler.step(pred_noise, timestep, latents).prev_sample

    image = decode_latents(latents, vae, device, vae_dtype)[0]
    config.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = config.output_dir / f"sample_step{step:06d}.png"
    image.save(output_path)
    print("saved sample:", output_path)
    return output_path


def main() -> None:
    config = parse_args()
    seed_everything(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu" if config.cpu or not torch.cuda.is_available() else "cuda")
    vae_dtype = torch.float16 if device.type == "cuda" else torch.float32
    print("device:", device)
    print("dataset:", config.dataset_dir)
    print("num_images:", config.num_images)
    print("batch_size:", config.batch_size)
    print("epochs:", config.epochs if config.epochs is not None else "step mode")
    print("train_steps:", config.train_steps)
    print("checkpoint:", config.checkpoint_path)
    print("attention_levels:", "auto" if config.attention_levels is None else config.attention_levels)
    print("attention_heads:", config.attention_heads)
    print("attention_head_dim:", config.attention_head_dim)
    print("transformer_depth:", config.transformer_depth)

    dataset = PokemonCaptionDataset(config.dataset_dir, config.image_size, config.num_images)
    print(f"loaded dataset examples: {len(dataset)}")
    tokenizer, text_encoder, vae, scheduler = load_components(config, device, vae_dtype)
    show_cuda_memory("after loading frozen components", device)

    cache = precompute_training_cache(dataset, tokenizer, text_encoder, vae, device, vae_dtype)
    empty_text_embeddings, empty_attention_mask = encode_prompts([""], tokenizer, text_encoder, device)
    empty_text_embeddings = empty_text_embeddings.cpu()
    empty_attention_mask = empty_attention_mask.cpu()
    show_cuda_memory("after precomputing cache", device)

    total_train_steps = compute_total_train_steps(config, dataset_size=cache["latents"].shape[0])
    steps_per_epoch = math.ceil(cache["latents"].shape[0] / config.batch_size)
    if config.epochs is not None:
        print("steps_per_epoch:", steps_per_epoch)
    print("target_global_step:", total_train_steps)

    unet = create_unet(config, text_encoder.config.hidden_size, device)
    optimizer = torch.optim.AdamW(unet.parameters(), lr=config.learning_rate)
    start_step = 0
    loss_history: List[float] = []
    if config.resume:
        start_step, loss_history = load_checkpoint(config.checkpoint_path, unet, optimizer, device)

    running_loss = None
    step = start_step

    def handle_step_end(current_step: int, stats: Dict[str, Any]) -> None:
        nonlocal running_loss
        loss_history.append(stats["loss"])
        running_loss = stats["loss"] if running_loss is None else 0.95 * running_loss + 0.05 * stats["loss"]

        if current_step == 1 or current_step % config.print_every == 0:
            epoch_text = ""
            if config.epochs is not None:
                epoch = math.ceil(current_step / steps_per_epoch)
                epoch_step = ((current_step - 1) % steps_per_epoch) + 1
                epoch_text = f" | epoch {epoch}/{config.epochs} batch {epoch_step}/{steps_per_epoch}"
            print(
                f"step {current_step:06d}/{total_train_steps:06d}{epoch_text} | "
                f"loss {stats['loss']:.6f} | ema {running_loss:.6f} | "
                f"grad {stats['grad_norm']:.4f} | batch {stats['batch_size']} | "
                f"caption: {stats['caption'][:80]}"
            )
        if config.save_every > 0 and current_step % config.save_every == 0:
            save_checkpoint(config.checkpoint_path, unet, optimizer, config, current_step, loss_history)
        if config.sample_every > 0 and current_step % config.sample_every == 0:
            generate_sample(config.prompt, unet, tokenizer, text_encoder, vae, config, device, vae_dtype, current_step)

    if config.epochs is None:
        while step < total_train_steps:
            step += 1
            stats = train_random_step(
                unet,
                optimizer,
                scheduler,
                cache,
                empty_text_embeddings,
                empty_attention_mask,
                config,
                device,
            )
            handle_step_end(step, stats)
    else:
        start_epoch = start_step // steps_per_epoch
        epoch_generator = torch.Generator().manual_seed(config.seed)
        for epoch_index in range(start_epoch, config.epochs):
            batches = build_epoch_batches(
                dataset_size=cache["latents"].shape[0],
                batch_size=config.batch_size,
                device=device,
                generator=epoch_generator,
            )
            for batch_indices in batches:
                if step >= total_train_steps:
                    break
                step += 1
                if step <= start_step:
                    continue
                latents, text_embeddings, attention_mask, captions = pick_batch_by_indices(cache, batch_indices, device)
                stats = train_one_step(
                    unet,
                    optimizer,
                    scheduler,
                    latents,
                    text_embeddings,
                    attention_mask,
                    captions,
                    empty_text_embeddings,
                    empty_attention_mask,
                    config,
                    device,
                )
                handle_step_end(step, stats)

    save_checkpoint(config.checkpoint_path, unet, optimizer, config, total_train_steps, loss_history)
    if config.sample_after:
        generate_sample(
            config.prompt,
            unet,
            tokenizer,
            text_encoder,
            vae,
            config,
            device,
            vae_dtype,
            total_train_steps,
        )

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("training finished")


if __name__ == "__main__":
    main()
