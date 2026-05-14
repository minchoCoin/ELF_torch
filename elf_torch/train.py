import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch
from torch.utils.data import DataLoader, Dataset

from elf_torch import ELF_B, ELF_L, ELF_M, ELFTrainingConfig, FrozenT5Embedder, SamplingConfig, elf_loss
from elf_torch.config.io import apply_overrides, load_yaml, update_namespace_from_dict
from elf_torch.module.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from elf_torch.module.ema import ExponentialMovingAverage
from elf_torch.module.encoder import build_self_attn_cond_masks, load_t5_tokenizer
from elf_torch.module.evaluate import evaluate_generation
from elf_torch.module.optim import build_optimizer
from elf_torch.module.schedule import build_lr_scheduler


MODEL_BUILDERS = {"ELF-B": ELF_B, "ELF-M": ELF_M, "ELF-L": ELF_L}


class TokenizedDataset(Dataset):
    def __init__(self, examples: Iterable[Dict[str, Any]]) -> None:
        self.examples = list(examples)
        if not self.examples:
            raise ValueError("Dataset is empty")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.examples[idx]


def load_tokenized_examples(path: Optional[str], *, synthetic_examples: int, vocab_size: int) -> TokenizedDataset:
    if path is None:
        print("No --data provided; using synthetic token ids for a smoke-training run.")
        return TokenizedDataset(
            {"input_ids": torch.randint(0, vocab_size, (64,), dtype=torch.long)}
            for _ in range(synthetic_examples)
        )
    if path.endswith(".pt") or path.endswith(".pth"):
        return TokenizedDataset(normalize_torch_saved_dataset(torch.load(path, map_location="cpu")))
    if path.endswith(".jsonl"):
        return TokenizedDataset(load_jsonl_examples([Path(path)]))
    path_obj = Path(path)
    if path_obj.is_dir():
        jsonl_files = sorted(path_obj.glob("*.jsonl"))
        if jsonl_files:
            return TokenizedDataset(load_jsonl_examples(jsonl_files))

    try:
        from datasets import DatasetDict, load_dataset, load_from_disk
    except ImportError as exc:
        raise ImportError("Install `datasets` to load HuggingFace or Arrow datasets") from exc

    try:
        ds = load_dataset(path)
    except Exception:
        ds = load_from_disk(path)
    if isinstance(ds, DatasetDict):
        split = "train" if "train" in ds else next(iter(ds.keys()))
        ds = ds[split]
    return TokenizedDataset(ds)


def load_jsonl_examples(paths: List[Path]) -> List[Dict[str, Any]]:
    examples: List[Dict[str, Any]] = []
    import json

    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    examples.append(json.loads(line))
    return examples


def normalize_torch_saved_dataset(obj: Any) -> List[Dict[str, Any]]:
    if isinstance(obj, list):
        return obj
    if not isinstance(obj, dict):
        raise ValueError(".pt data must be a list of examples or a dict of tensors/lists")
    input_ids = obj.get("input_ids", obj.get("target_ids"))
    if input_ids is None:
        raise ValueError(".pt dict must contain input_ids or target_ids")
    condition_input_ids = obj.get("condition_input_ids")
    examples = []
    for i in range(len(input_ids)):
        item = {"input_ids": input_ids[i]}
        if condition_input_ids is not None:
            item["condition_input_ids"] = condition_input_ids[i]
        examples.append(item)
    return examples


def _to_1d_long(value) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().long().flatten()
    return torch.as_tensor(value, dtype=torch.long).flatten()


def pad_and_truncate(ids_list: List[torch.Tensor], target_len: int, pad_token_id: int):
    ids = torch.full((len(ids_list), target_len), pad_token_id, dtype=torch.long)
    lengths = torch.zeros(len(ids_list), dtype=torch.long)
    for i, item in enumerate(ids_list):
        item = item[:target_len]
        ids[i, : item.numel()] = item
        lengths[i] = item.numel()
    return ids, lengths


def make_collate_fn(max_length: int, max_input_length: Optional[int], pad_token_id: int):
    def collate(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        seqs, cond_lens = [], []
        for item in batch:
            target = _to_1d_long(item["input_ids"])
            cond = item.get("condition_input_ids")
            if cond is not None:
                cond = _to_1d_long(cond)
                if max_input_length is not None:
                    cond = cond[:max_input_length]
                seq = torch.cat([cond, target], dim=0)
                cond_lens.append(cond.numel())
            else:
                seq = target
                cond_lens.append(0)
            seqs.append(seq)

        input_ids, total_lens = pad_and_truncate(seqs, max_length, pad_token_id)
        cond_lens = torch.as_tensor(cond_lens, dtype=torch.long).clamp(max=max_length)
        pos = torch.arange(max_length).unsqueeze(0)
        is_cond = pos < cond_lens[:, None]
        is_valid = pos < total_lens[:, None]
        encoder_attention_mask, attention_mask, cond_seq_mask = build_self_attn_cond_masks(is_cond, is_valid)
        return {
            "input_ids": input_ids,
            "encoder_attention_mask": encoder_attention_mask,
            "attention_mask": attention_mask,
            "cond_seq_mask": cond_seq_mask,
        }

    return collate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train PyTorch ELF")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--config_override", action="append", default=[])
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--eval_data", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="outputs/elf_torch")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--no_auto_resume", action="store_true")
    parser.add_argument("--model", choices=MODEL_BUILDERS.keys(), default="ELF-B")
    parser.add_argument("--encoder_model", type=str, default="google-t5/t5-small")
    parser.add_argument("--latent_mean", type=float, default=0.0)
    parser.add_argument("--latent_std", type=float, default=0.2)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--max_input_length", type=int, default=None)
    parser.add_argument("--pad_token", choices=["pad", "eos"], default="pad")
    parser.add_argument("--vocab_size", type=int, default=None)
    parser.add_argument("--bottleneck_dim", type=int, default=128)
    parser.add_argument("--denoiser_p_mean", type=float, default=-1.5)
    parser.add_argument("--denoiser_p_std", type=float, default=0.8)
    parser.add_argument("--denoiser_noise_scale", type=float, default=2.0)
    parser.add_argument("--t_eps", type=float, default=5e-2)
    parser.add_argument("--time_schedule", choices=["logit_normal", "uniform"], default="logit_normal")
    parser.add_argument("--decoder_prob", type=float, default=0.2)
    parser.add_argument("--decoder_noise_scale", type=float, default=5.0)
    parser.add_argument("--decoder_p_mean", type=float, default=0.8)
    parser.add_argument("--decoder_p_std", type=float, default=0.8)
    parser.add_argument("--self_cond_prob", type=float, default=0.5)
    parser.add_argument("--self_cond_cfg_min", type=float, default=0.5)
    parser.add_argument("--self_cond_cfg_max", type=float, default=5.0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--optimizer", choices=["adamw", "muon"], default="muon")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--lr_schedule", choices=["constant", "cosine"], default="constant")
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--min_lr_ratio", type=float, default=0.0)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--ema_decay", type=float, default=0.9999)
    parser.add_argument("--disable_ema", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--save_every", type=int, default=0)
    parser.add_argument("--eval_every", type=int, default=0)
    parser.add_argument("--eval_samples", type=int, default=64)
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--eval_steps", type=int, default=16)
    parser.add_argument("--eval_sampler", choices=["ode", "sde"], default="sde")
    parser.add_argument("--eval_sde_gamma", type=float, default=1.5)
    parser.add_argument("--eval_self_cond_cfg_scale", type=float, default=3.0)
    parser.add_argument("--eval_cfg_scale", type=float, default=1.0)
    parser.add_argument("--metric_task", choices=["auto", "bleu", "rouge", "translation", "summarization"], default="auto")
    parser.add_argument("--compute_ppl", action="store_true")
    parser.add_argument("--ppl_model", type=str, default="gpt2-large")
    parser.add_argument("--ppl_batch_size", type=int, default=4)
    parser.add_argument("--synthetic_examples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def parse_args() -> argparse.Namespace:
    parser = build_parser()
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default=None)
    pre_parser.add_argument("--config_override", action="append", default=[])
    known, _ = pre_parser.parse_known_args()
    config_data = apply_overrides(load_yaml(known.config), known.config_override)
    parser.set_defaults(**{k: v for k, v in config_data.items() if not isinstance(v, dict)})
    args = parser.parse_args()
    return update_namespace_from_dict(args, {k: v for k, v in config_data.items() if isinstance(v, dict)})


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_t5_tokenizer(args.encoder_model)
    pad_token_id = tokenizer.eos_token_id if args.pad_token == "eos" else tokenizer.pad_token_id
    if pad_token_id is None:
        raise ValueError(f"Tokenizer for {args.encoder_model!r} has no {args.pad_token} token")
    vocab_size = args.vocab_size or tokenizer.vocab_size

    train_dataset = load_tokenized_examples(args.data, synthetic_examples=args.synthetic_examples, vocab_size=vocab_size)
    collate_fn = make_collate_fn(args.max_length, args.max_input_length, pad_token_id)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
        collate_fn=collate_fn,
    )
    eval_loader = None
    if args.eval_data:
        eval_dataset = load_tokenized_examples(args.eval_data, synthetic_examples=0, vocab_size=vocab_size)
        eval_loader = DataLoader(
            eval_dataset,
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
            collate_fn=collate_fn,
        )

    embedder = FrozenT5Embedder(args.encoder_model, latent_mean=args.latent_mean, latent_std=args.latent_std).to(device)
    model = MODEL_BUILDERS[args.model](
        text_encoder_dim=embedder.d_model,
        max_length=args.max_length,
        vocab_size=vocab_size,
        bottleneck_dim=args.bottleneck_dim,
    ).to(device)

    train_config = ELFTrainingConfig(
        denoiser_p_mean=args.denoiser_p_mean,
        denoiser_p_std=args.denoiser_p_std,
        denoiser_noise_scale=args.denoiser_noise_scale,
        t_eps=args.t_eps,
        time_schedule=args.time_schedule,
        decoder_prob=args.decoder_prob,
        decoder_noise_scale=args.decoder_noise_scale,
        decoder_p_mean=args.decoder_p_mean,
        decoder_p_std=args.decoder_p_std,
        self_cond_prob=args.self_cond_prob,
        self_cond_cfg_min=args.self_cond_cfg_min,
        self_cond_cfg_max=args.self_cond_cfg_max,
        encoder_model_name=args.encoder_model,
        latent_mean=args.latent_mean,
        latent_std=args.latent_std,
        pad_token=args.pad_token,
    )
    optimizer = build_optimizer(model, args.optimizer, args.lr, args.weight_decay)
    total_optimizer_steps = max(1, (len(train_loader) * args.epochs + args.grad_accum_steps - 1) // args.grad_accum_steps)
    scheduler = build_lr_scheduler(
        optimizer,
        total_steps=total_optimizer_steps,
        warmup_steps=args.warmup_steps,
        schedule=args.lr_schedule,
        min_lr_ratio=args.min_lr_ratio,
    )
    ema = None if args.disable_ema else ExponentialMovingAverage(model, decay=args.ema_decay)

    start_epoch, step = 0, 0
    resume_path = args.resume
    if resume_path is None and not args.no_auto_resume:
        latest = latest_checkpoint(output_dir)
        resume_path = str(latest) if latest is not None else None
    if resume_path:
        payload = load_checkpoint(resume_path, model=model, optimizer=optimizer, scheduler=scheduler, ema=ema, map_location=device)
        step = int(payload.get("step", 0))
        start_epoch = int(payload.get("epoch", 0))
        print(f"Resumed from {resume_path} at epoch={start_epoch} step={step}")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, args.epochs):
        for micro_step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            encoder_attention_mask = batch["encoder_attention_mask"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            cond_seq_mask = batch["cond_seq_mask"].to(device)

            x0 = embedder(input_ids, encoder_attention_mask)
            loss, metrics = elf_loss(
                model,
                x0,
                input_ids,
                attention_mask=attention_mask,
                cond_seq_mask=cond_seq_mask,
                config=train_config,
            )
            (loss / args.grad_accum_steps).backward()

            if micro_step % args.grad_accum_steps == 0 or micro_step == len(train_loader):
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if ema is not None:
                    ema.update(model)

                if step % args.log_every == 0 or step == 1:
                    lr = optimizer.param_groups[0]["lr"]
                    print(
                        f"epoch={epoch + 1} step={step} lr={lr:.3e} "
                        f"loss={metrics['loss'].item():.4f} "
                        f"l2={metrics['l2_loss'].item():.4f} ce={metrics['ce_loss'].item():.4f}"
                    )
                if args.save_every and step % args.save_every == 0:
                    path = save_checkpoint(
                        output_dir,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        ema=ema,
                        args=args,
                        train_config=asdict(train_config),
                        text_encoder_dim=embedder.d_model,
                        vocab_size=vocab_size,
                        step=step,
                        epoch=epoch,
                    )
                    print(f"Saved checkpoint to {path}")
                if args.eval_every and step % args.eval_every == 0:
                    run_eval(args, model, ema, tokenizer, embedder, train_config, eval_loader, device, embedder.d_model, step)

        path = save_checkpoint(
            output_dir,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            ema=ema,
            args=args,
            train_config=asdict(train_config),
            text_encoder_dim=embedder.d_model,
            vocab_size=vocab_size,
            step=step,
            epoch=epoch + 1,
        )
        print(f"Saved checkpoint to {path}")

    if args.eval_every:
        run_eval(args, model, ema, tokenizer, embedder, train_config, eval_loader, device, embedder.d_model, step)


def run_eval(args, model, ema, tokenizer, embedder, train_config, eval_loader, device, text_encoder_dim: int, step: int) -> None:
    sampling_config = SamplingConfig(
        sampling_method=args.eval_sampler,
        num_sampling_steps=args.eval_steps,
        cfg_scale=args.eval_cfg_scale,
        self_cond_cfg_scale=args.eval_self_cond_cfg_scale,
        sde_gamma=args.eval_sde_gamma,
        seed=args.seed + step,
    )
    output_path = Path(args.output_dir) / "eval" / f"samples_step{step}.jsonl"
    ctx = ema.average_parameters(model) if ema is not None else nullcontext()
    with ctx:
        metrics = evaluate_generation(
            model=model,
            tokenizer=tokenizer,
            train_config=train_config,
            sampling_config=sampling_config,
            device=device,
            num_samples=args.eval_samples,
            batch_size=args.eval_batch_size,
            max_length=args.max_length,
            text_encoder_dim=text_encoder_dim,
            output_path=output_path,
            eval_loader=eval_loader,
            embedder=embedder if eval_loader is not None else None,
            compute_ppl=args.compute_ppl,
            ppl_model=args.ppl_model,
            ppl_batch_size=args.ppl_batch_size,
            metric_task=args.metric_task,
        )
    print("eval " + " ".join(f"{k}={v}" for k, v in metrics.items()))


class nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


if __name__ == "__main__":
    main()
