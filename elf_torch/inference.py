import argparse
import json
import time
from pathlib import Path

import torch

from elf_torch import ELF_B, ELF_L, ELF_M, ELFTrainingConfig, SamplingConfig, decode_tokens, generate_latents
from elf_torch.module.checkpoint import latest_checkpoint
from elf_torch.module.ema import ExponentialMovingAverage
from elf_torch.module.encoder import FrozenT5Embedder, build_self_attn_cond_masks, load_t5_tokenizer


MODEL_BUILDERS = {
    "ELF-B": ELF_B,
    "ELF-M": ELF_M,
    "ELF-L": ELF_L,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PyTorch ELF latent generation and final token decoding")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output", type=str, default="outputs/generated_tokens.jsonl")
    parser.add_argument("--model", choices=MODEL_BUILDERS.keys(), default="ELF-B")
    parser.add_argument("--text_encoder_dim", type=int, default=512)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--max_input_length", type=int, default=None)
    parser.add_argument("--target_length", type=int, default=None)
    parser.add_argument("--vocab_size", type=int, default=32128)
    parser.add_argument("--bottleneck_dim", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_batches", type=int, default=1)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--sampler", choices=["ode", "sde"], default="sde")
    parser.add_argument("--self_cond_cfg_scale", type=float, default=3.0)
    parser.add_argument("--cfg_scale", type=float, default=1.0)
    parser.add_argument("--sde_gamma", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use_raw_weights", action="store_true", help="Use raw model weights instead of EMA when available")
    parser.add_argument("--num_threads", type=int, default=None, help="CPU intra-op thread count")
    parser.add_argument("--num_interop_threads", type=int, default=None, help="CPU inter-op thread count")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--prompt_file", type=str, default=None, help="One prompt per line")
    parser.add_argument("--encoder_model", type=str, default=None)
    parser.add_argument("--live_window", action="store_true", help="Show decoded text in a small live window")
    parser.add_argument("--live_window_title", type=str, default="ELF Generation")
    parser.add_argument("--keep_live_window", action="store_true", help="Keep the live window open after generation")
    parser.add_argument("--live_step_preview", action="store_true", help="Decode and show text after each denoising step")
    parser.add_argument("--live_step_interval", type=int, default=1, help="Show every N denoising steps when previewing")
    return parser.parse_args()


class LiveTextWindow:
    def __init__(self, title: str) -> None:
        import tkinter as tk
        from tkinter.scrolledtext import ScrolledText

        self.root = tk.Tk()
        self.root.title(title)
        self.text = ScrolledText(self.root, width=110, height=32, wrap="word")
        self.text.pack(fill="both", expand=True)
        self.root.update()

    def append(self, text: str) -> None:
        self.text.insert("end", text)
        self.text.see("end")
        self.root.update_idletasks()
        self.root.update()

    def wait(self) -> None:
        self.append("\n[done] Close this window to exit.\n")
        self.root.mainloop()


def load_prompts(args) -> list[str]:
    prompts = []
    if args.prompt is not None:
        prompts.append(args.prompt)
    if args.prompt_file is not None:
        with Path(args.prompt_file).open("r", encoding="utf-8") as f:
            prompts.extend(line.rstrip("\n") for line in f if line.strip())
    return prompts


def build_prompt_batch(prompts, tokenizer, embedder, *, max_input_length, target_length, device):
    encoded = [
        tokenizer(prompt, add_special_tokens=False)["input_ids"][:max_input_length]
        for prompt in prompts
    ]
    batch = len(encoded)
    total_length = max_input_length + target_length
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids = torch.full((batch, total_length), pad_token_id, dtype=torch.long, device=device)
    cond_lens = torch.zeros(batch, dtype=torch.long, device=device)
    for i, ids in enumerate(encoded):
        ids_tensor = torch.as_tensor(ids, dtype=torch.long, device=device)
        input_ids[i, : ids_tensor.numel()] = ids_tensor
        cond_lens[i] = ids_tensor.numel()

    pos = torch.arange(total_length, device=device).unsqueeze(0)
    is_cond = pos < cond_lens[:, None]
    is_valid = pos < (cond_lens[:, None] + target_length)
    encoder_attention_mask, attention_mask, cond_seq_mask = build_self_attn_cond_masks(is_cond, is_valid)
    cond_latents = embedder(input_ids, encoder_attention_mask)
    cond_seq = torch.where(cond_seq_mask.unsqueeze(-1).bool(), cond_latents, torch.zeros_like(cond_latents))
    return input_ids, cond_seq, cond_seq_mask, attention_mask


def decode_target_text(tokenizer, token_ids, attention_mask, cond_seq_mask):
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    eos_token_id = tokenizer.eos_token_id
    texts = []
    rows = []
    for ids, valid, cond in zip(token_ids.cpu(), attention_mask.cpu(), cond_seq_mask.cpu()):
        keep = (valid > 0) & (cond == 0)
        row = ids[keep].tolist()
        cleaned = []
        for tok in row:
            if eos_token_id is not None and tok == eos_token_id:
                break
            if tok != pad_token_id:
                cleaned.append(tok)
        rows.append(row)
        texts.append(tokenizer.decode(cleaned, skip_special_tokens=True))
    return rows, texts


def decode_full_text(tokenizer, token_ids):
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    eos_token_id = tokenizer.eos_token_id
    texts = []
    rows = []
    for ids in token_ids.cpu():
        row = ids.tolist()
        cleaned = []
        for tok in row:
            if eos_token_id is not None and tok == eos_token_id:
                break
            if tok != pad_token_id:
                cleaned.append(tok)
        rows.append(row)
        texts.append(tokenizer.decode(cleaned, skip_special_tokens=True))
    return rows, texts


def make_step_preview_callback(
    *,
    live_window,
    tokenizer,
    model,
    self_cond_cfg_scale,
    conditional,
    attention_mask,
    cond_seq_mask,
    prompt_batch,
    interval,
):
    interval = max(1, interval)

    def callback(step: int, total_steps: int, z: torch.Tensor) -> None:
        if step % interval != 0 and step != total_steps:
            return
        token_ids = decode_tokens(
            model,
            z,
            self_cond_cfg_scale=self_cond_cfg_scale,
            attention_mask=attention_mask,
        )
        live_window.append(f"--- denoising step {step}/{total_steps} ---\n")
        if conditional:
            _, texts = decode_target_text(tokenizer, token_ids, attention_mask, cond_seq_mask)
            for idx, text in enumerate(texts):
                prompt = prompt_batch[idx] if prompt_batch is not None else ""
                live_window.append(f"[{idx}] prompt: {prompt}\n{text}\n\n")
        else:
            _, texts = decode_full_text(tokenizer, token_ids)
            for idx, text in enumerate(texts):
                live_window.append(f"[{idx}]\n{text}\n\n")

    return callback


def main() -> None:
    args = parse_args()
    if args.num_threads is not None:
        torch.set_num_threads(args.num_threads)
    if args.num_interop_threads is not None:
        torch.set_num_interop_threads(args.num_interop_threads)
    device = torch.device(args.device)
    if device.type == "cpu":
        print(
            f"CPU threads: intra-op={torch.get_num_threads()} "
            f"inter-op={torch.get_num_interop_threads()}"
        )
    checkpoint = None
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        if checkpoint_path.is_dir():
            checkpoint_path = latest_checkpoint(checkpoint_path)
            if checkpoint_path is None:
                raise FileNotFoundError(f"No checkpoint found in {args.checkpoint}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model_args = checkpoint.get("model_args", {})
        args.model = model_args.get("model", args.model)
        args.text_encoder_dim = model_args.get("text_encoder_dim", args.text_encoder_dim)
        args.max_length = model_args.get("max_length", args.max_length)
        args.vocab_size = model_args.get("vocab_size", args.vocab_size)
        args.bottleneck_dim = model_args.get("bottleneck_dim", args.bottleneck_dim)
        args.encoder_model = args.encoder_model or model_args.get("encoder_model")

    model = MODEL_BUILDERS[args.model](
        text_encoder_dim=args.text_encoder_dim,
        max_length=args.max_length,
        vocab_size=args.vocab_size,
        bottleneck_dim=args.bottleneck_dim,
    ).to(device)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        if not args.use_raw_weights and checkpoint.get("ema_state_dict") is not None:
            ema = ExponentialMovingAverage(model)
            ema.load_state_dict(checkpoint["ema_state_dict"])
            ema.copy_to(model)
            print("Loaded EMA weights for inference.")
    else:
        print("No --checkpoint provided; generating with randomly initialized weights.")
    model.eval()

    train_config_payload = checkpoint.get("train_config") if checkpoint is not None else None
    if isinstance(train_config_payload, dict):
        train_config = ELFTrainingConfig(**{k: v for k, v in train_config_payload.items() if hasattr(ELFTrainingConfig, k)})
    elif isinstance(train_config_payload, ELFTrainingConfig):
        train_config = train_config_payload
    else:
        train_config = ELFTrainingConfig()
    args.encoder_model = args.encoder_model or train_config.encoder_model_name
    sampling_config = SamplingConfig(
        sampling_method=args.sampler,
        num_sampling_steps=args.steps,
        cfg_scale=args.cfg_scale,
        self_cond_cfg_scale=args.self_cond_cfg_scale,
        sde_gamma=args.sde_gamma,
        seed=args.seed,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(args)
    conditional = len(prompts) > 0
    tokenizer = None
    embedder = None
    live_window = LiveTextWindow(args.live_window_title) if (args.live_window or args.live_step_preview) else None
    if conditional:
        args.target_length = args.target_length or max(1, args.max_length - (args.max_input_length or args.max_length // 2))
        args.max_input_length = args.max_input_length or (args.max_length - args.target_length)
        args.max_length = args.max_input_length + args.target_length
        if args.max_length > model.max_length:
            raise ValueError(
                f"Prompt total length {args.max_length} exceeds model max_length {model.max_length}. "
                "Use a checkpoint/model initialized with a larger max_length or reduce lengths."
            )
        tokenizer = load_t5_tokenizer(args.encoder_model)
        embedder = FrozenT5Embedder(
            args.encoder_model,
            latent_mean=train_config.latent_mean,
            latent_std=train_config.latent_std,
        ).to(device)
        print(
            f"Conditional inference: prompts={len(prompts)} "
            f"max_input_length={args.max_input_length} target_length={args.target_length}"
        )
    elif live_window is not None:
        tokenizer = load_t5_tokenizer(args.encoder_model)
    sample_id = 0
    total_tokens = 0
    total_generation_time = 0.0
    total_decode_time = 0.0
    total_start = time.perf_counter()
    with output.open("w", encoding="utf-8") as f:
        for batch_idx in range(args.num_batches):
            sampling_config.seed = args.seed + batch_idx
            cond_seq = None
            cond_seq_mask = None
            attention_mask = None
            prompt_batch = None
            current_batch_size = args.batch_size
            if conditional:
                start = (batch_idx * args.batch_size) % len(prompts)
                prompt_batch = [prompts[(start + i) % len(prompts)] for i in range(args.batch_size)]
                _, cond_seq, cond_seq_mask, attention_mask = build_prompt_batch(
                    prompt_batch,
                    tokenizer,
                    embedder,
                    max_input_length=args.max_input_length,
                    target_length=args.target_length,
                    device=device,
                )
                current_batch_size = len(prompt_batch)
            gen_start = time.perf_counter()
            step_callback = None
            if args.live_step_preview and live_window is not None:
                step_callback = make_step_preview_callback(
                    live_window=live_window,
                    tokenizer=tokenizer,
                    model=model,
                    self_cond_cfg_scale=args.self_cond_cfg_scale,
                    conditional=conditional,
                    attention_mask=attention_mask,
                    cond_seq_mask=cond_seq_mask,
                    prompt_batch=prompt_batch,
                    interval=args.live_step_interval,
                )
            latents = generate_latents(
                model,
                shape=(current_batch_size, args.max_length, args.text_encoder_dim),
                train_config=train_config,
                sampling_config=sampling_config,
                cond_seq=cond_seq,
                cond_seq_mask=cond_seq_mask,
                attention_mask=attention_mask,
                device=device,
                step_callback=step_callback,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            total_generation_time += time.perf_counter() - gen_start

            decode_start = time.perf_counter()
            token_ids = decode_tokens(
                model,
                latents,
                self_cond_cfg_scale=args.self_cond_cfg_scale,
                attention_mask=attention_mask,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            total_decode_time += time.perf_counter() - decode_start
            if conditional:
                target_rows, texts = decode_target_text(tokenizer, token_ids, attention_mask, cond_seq_mask)
                total_tokens += sum(len(row) for row in target_rows)
                for prompt, row, text in zip(prompt_batch, target_rows, texts):
                    f.write(json.dumps({"id": sample_id, "prompt": prompt, "token_ids": row, "text": text}, ensure_ascii=False) + "\n")
                    if live_window is not None:
                        live_window.append(f"[{sample_id}] prompt: {prompt}\n{text}\n\n")
                    sample_id += 1
                continue
            total_tokens += token_ids.numel()
            if tokenizer is not None:
                rows, texts = decode_full_text(tokenizer, token_ids)
            else:
                rows = token_ids.cpu().tolist()
                texts = [None] * len(rows)
            for row, text in zip(rows, texts):
                payload = {"id": sample_id, "token_ids": row}
                if text is not None:
                    payload["text"] = text
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
                if live_window is not None:
                    live_window.append(f"[{sample_id}]\n{text or ''}\n\n")
                sample_id += 1
    total_time = time.perf_counter() - total_start
    gen_tokens_per_sec = total_tokens / total_generation_time if total_generation_time > 0 else 0.0
    total_tokens_per_sec = total_tokens / total_time if total_time > 0 else 0.0
    print(f"Saved {sample_id} token-id samples to {output}")
    print(
        f"Generation time: {total_generation_time:.3f}s | "
        f"Decode time: {total_decode_time:.3f}s | "
        f"Total time: {total_time:.3f}s"
    )
    print(
        f"Tokens: {total_tokens} | "
        f"Generation tokens/s: {gen_tokens_per_sec:.2f} | "
        f"End-to-end tokens/s: {total_tokens_per_sec:.2f}"
    )
    if live_window is not None and args.keep_live_window:
        live_window.wait()


if __name__ == "__main__":
    main()
