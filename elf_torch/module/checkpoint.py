from pathlib import Path
from typing import Optional

import torch


def latest_checkpoint(output_dir: str | Path) -> Optional[Path]:
    output_dir = Path(output_dir)
    latest = output_dir / "latest.pt"
    if latest.exists():
        return latest
    checkpoints = sorted(output_dir.glob("checkpoint_step*.pt"))
    return checkpoints[-1] if checkpoints else None


def save_checkpoint(
    output_dir: str | Path,
    *,
    model,
    optimizer,
    scheduler,
    ema,
    args,
    train_config,
    text_encoder_dim: int,
    vocab_size: int,
    step: int,
    epoch: int,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "ema_state_dict": ema.state_dict() if ema is not None else None,
        "model_args": {
            "model": args.model,
            "encoder_model": args.encoder_model,
            "text_encoder_dim": text_encoder_dim,
            "max_length": args.max_length,
            "vocab_size": vocab_size,
            "bottleneck_dim": args.bottleneck_dim,
        },
        "train_config": train_config,
        "step": step,
        "epoch": epoch,
        "args": vars(args),
    }
    path = output_dir / f"checkpoint_step{step}.pt"
    torch.save(payload, path)
    torch.save(payload, output_dir / "latest.pt")
    return path


def load_checkpoint(path, *, model, optimizer=None, scheduler=None, ema=None, map_location="cpu"):
    payload = torch.load(path, map_location=map_location)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if ema is not None and payload.get("ema_state_dict") is not None:
        ema.load_state_dict(payload["ema_state_dict"])
    return payload
