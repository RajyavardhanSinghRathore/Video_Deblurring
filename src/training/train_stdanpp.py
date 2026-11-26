"""Train the native STDAN++-style model on the official REDS partitions."""
import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torch.optim.lr_scheduler import CosineAnnealingLR
import yaml

from src.data.config_utils import get_project_root
from src.data.dataset import REDSVideoDeblurDataset
from src.models.stdanpp_adapter import STDANPPAdapter
from src.preprocessing.paired_transforms import PairedTransformPipeline


def _validation_indices(dataset: REDSVideoDeblurDataset, frames_per_sequence: int, seed: int) -> List[int]:
    grouped: Dict[str, List[int]] = {}
    for index, sample in enumerate(dataset.samples):
        grouped.setdefault(sample["sequence_id"], []).append(index)
    rng = random.Random(seed)
    selected = []
    for sequence_id in sorted(grouped):
        indices = grouped[sequence_id]
        if len(indices) > frames_per_sequence:
            indices = sorted(rng.sample(indices, frames_per_sequence))
        selected.extend(indices)
    return selected


@torch.no_grad()
def evaluate_validation(
    adapter: STDANPPAdapter,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, float]:
    was_training = adapter.model.training
    adapter.model.eval()
    loss_sum = 0.0
    squared_error_sum = 0.0
    pixel_count = 0
    batch_count = 0
    try:
        for batch in loader:
            video, target = adapter.prepare_batch(batch, device)
            if target is None:
                raise RuntimeError("Validation data must include val_sharp targets")
            with torch.amp.autocast(
                device_type="cuda", enabled=use_amp and device.type == "cuda"
            ):
                prediction = adapter(video)
                loss = adapter.compute_loss(prediction, target)
            prediction = prediction.float().clamp(0.0, 1.0)
            target = target.float().clamp(0.0, 1.0)
            squared_error_sum += (prediction - target).square().sum().item()
            pixel_count += target.numel()
            loss_sum += loss.item()
            batch_count += 1
    finally:
        adapter.model.train(was_training)
    if batch_count == 0 or pixel_count == 0:
        raise RuntimeError("Validation produced no paired samples; check val_blur/val_sharp and the split manifest")
    mse = squared_error_sum / pixel_count
    psnr = float("inf") if mse == 0.0 else -10.0 * math.log10(mse)
    return loss_sum / batch_count, psnr


def train_stdanpp(
    config_path: Optional[Path] = None,
    total_steps: Optional[int] = None,
    val_freq: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    resume_from: Optional[Path] = None,
    save_dir: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    root = project_root or get_project_root()
    config_path = config_path or root / "configs" / "stdanpp.yaml"
    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    train_config = config.get("train", {})
    validation_config = config.get("validation", {})
    total_steps = (
        int(train_config.get("total_steps", 10000))
        if total_steps is None else total_steps
    )
    val_freq = (
        int(validation_config.get("frequency", 1000))
        if val_freq is None else val_freq
    )
    batch_size = (
        int(train_config.get("batch_size", 2))
        if batch_size is None else batch_size
    )
    lr = (
        float(train_config.get("optimizer", {}).get("lr", 2e-4))
        if lr is None else lr
    )
    if total_steps <= 0 or val_freq <= 0 or batch_size <= 0 or lr <= 0:
        raise ValueError("total_steps, val_freq, batch_size, and lr must be positive")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    seed = int(config.get("experiment", {}).get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    adapter = STDANPPAdapter(config=config, project_root=root).to(device)
    train_transform = PairedTransformPipeline(
        crop_size=tuple(train_config.get("patch_size", (128, 128))),
        flip_h=True,
        flip_v=True,
        temporal_reverse=True,
        seed=seed,
    )
    train_dataset = REDSVideoDeblurDataset(
        partition="train",
        project_root=root,
        window_size=adapter.num_frame,
        boundary_policy=config.get("data", {}).get("boundary_policy", "replicate"),
        transform=train_transform,
    )
    validation_dataset = REDSVideoDeblurDataset(
        partition="val",
        project_root=root,
        window_size=adapter.num_frame,
        boundary_policy=config.get("data", {}).get("boundary_policy", "replicate"),
    )
    if len(train_dataset) < batch_size:
        raise RuntimeError(
            f"Found only {len(train_dataset)} training frames. Check data/raw/train_blur, "
            "train_sharp, and generate the REDS split manifest first."
        )
    if not train_dataset.samples or not validation_dataset.samples:
        raise RuntimeError("Training and validation partitions must both contain REDS samples")

    frames_per_sequence = int(validation_config.get("frames_per_sequence", 10))
    if frames_per_sequence <= 0:
        raise ValueError("validation.frames_per_sequence must be positive")
    validation_subset = Subset(
        validation_dataset,
        _validation_indices(
            validation_dataset,
            frames_per_sequence=frames_per_sequence,
            seed=int(validation_config.get("seed", seed)),
        ),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=int(train_config.get("num_workers", 0)),
        collate_fn=adapter.collate_fn,
    )
    validation_loader = DataLoader(
        validation_subset,
        batch_size=1,
        shuffle=False,
        num_workers=int(train_config.get("num_workers", 0)),
        collate_fn=adapter.collate_fn,
    )

    optimizer_config = train_config.get("optimizer", {})
    optimizer = torch.optim.AdamW(
        adapter.model.parameters(),
        lr=lr,
        betas=tuple(optimizer_config.get("betas", (0.9, 0.99))),
        weight_decay=float(optimizer_config.get("weight_decay", 1e-4)),
    )
    scheduler_config = train_config.get("scheduler", {})
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=int(scheduler_config.get("t_max", total_steps)),
        eta_min=float(scheduler_config.get("eta_min", 1e-6)),
    )
    use_amp = bool(train_config.get("use_amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start_step = 0
    best_val_psnr = -1.0
    if resume_from is not None:
        metadata = adapter.load_checkpoint(
            resume_from, optimizer=optimizer, scheduler=scheduler, scaler=scaler
        )
        start_step = metadata["step"]
        best_val_psnr = metadata["best_val_psnr"] or -1.0
        if start_step >= total_steps:
            raise ValueError(
                f"Checkpoint step {start_step} is already at or beyond total_steps={total_steps}"
            )

    run_dir = save_dir or (
        root / "experiments" / f"stdanpp_run_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_frequency = int(config.get("checkpoint", {}).get("save_latest_every", 500))
    if checkpoint_frequency <= 0:
        raise ValueError("checkpoint.save_latest_every must be positive")

    train_iterator = iter(train_loader)
    history = []
    started_at = time.time()
    adapter.model.train()
    for step in range(start_step + 1, total_steps + 1):
        try:
            batch = next(train_iterator)
        except StopIteration:
            train_iterator = iter(train_loader)
            batch = next(train_iterator)

        video, target = adapter.prepare_batch(batch, device)
        if target is None:
            raise RuntimeError("Training data must include train_sharp targets")
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type="cuda", enabled=use_amp and device.type == "cuda"
        ):
            prediction = adapter(video)
            loss = adapter.compute_loss(prediction, target)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            adapter.model.parameters(),
            max_norm=float(train_config.get("gradient_clip", 1.0)),
            error_if_nonfinite=False,
        )
        if not torch.isfinite(gradient_norm) and not use_amp:
            raise RuntimeError(
                f"Non-finite gradient norm at step {step} with automatic mixed "
                "precision disabled"
            )
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer_step_skipped = use_amp and scaler.get_scale() < previous_scale
        if optimizer_step_skipped:
            print(
                f"Warning: non-finite gradients at step {step}; skipped optimizer "
                f"update and reduced AMP scale to {scaler.get_scale():.1f}",
                flush=True,
            )
        else:
            scheduler.step()

        record: Dict[str, Any] = {
            "step": step,
            "train_loss": float(loss.item()),
            "gradient_norm": (
                float(gradient_norm.item())
                if torch.isfinite(gradient_norm)
                else None
            ),
            "optimizer_step_skipped": optimizer_step_skipped,
        }
        should_validate = step % val_freq == 0 or step == total_steps
        if should_validate:
            val_loss, val_psnr = evaluate_validation(
                adapter, validation_loader, device, use_amp
            )
            record.update({"val_loss": val_loss, "val_psnr": val_psnr})
            if val_psnr > best_val_psnr:
                best_val_psnr = val_psnr
                adapter.save_checkpoint(
                    checkpoint_dir / "best_checkpoint.pth",
                    optimizer,
                    scheduler,
                    scaler,
                    step,
                    best_val_psnr,
                )
            print(
                f"Step {step}/{total_steps} loss={loss.item():.6f} "
                f"val_loss={val_loss:.6f} val_psnr={val_psnr:.3f} dB",
                flush=True,
            )
        elif step == 1 or step % 100 == 0:
            print(
                f"Step {step}/{total_steps} loss={loss.item():.6f} "
                f"lr={optimizer.param_groups[0]['lr']:.2e}",
                flush=True,
            )

        if step % checkpoint_frequency == 0 or step == total_steps:
            adapter.save_checkpoint(
                checkpoint_dir / "latest_checkpoint.pth",
                optimizer,
                scheduler,
                scaler,
                step,
                best_val_psnr,
            )
        history.append(record)

    summary = {
        "model": "STDANPP",
        "start_step": start_step,
        "total_steps": total_steps,
        "best_val_psnr_db": best_val_psnr,
        "elapsed_seconds": time.time() - started_at,
        "device": str(device),
        "checkpoint": str(checkpoint_dir / "best_checkpoint.pth"),
        "history": history,
    }
    with open(run_dir / "training_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--total_steps", type=int, default=None)
    parser.add_argument("--val_freq", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--resume_from", type=Path, default=None)
    parser.add_argument("--save_dir", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    train_stdanpp(
        config_path=arguments.config,
        total_steps=arguments.total_steps,
        val_freq=arguments.val_freq,
        batch_size=arguments.batch_size,
        lr=arguments.lr,
        resume_from=arguments.resume_from,
        save_dir=arguments.save_dir,
    )
