from typing import Dict, List, Optional

import torch

from ..config import ELFTrainingConfig, SamplingConfig
from .metrics import bleu_score, generative_perplexity, rouge_scores, unigram_entropy
from .sampling import decode_tokens, generate_latents


def _decode_rows(tokenizer, rows, pad_token_id: int, eos_token_id: Optional[int]) -> List[str]:
    texts = []
    for row in rows:
        cleaned = []
        for tok in row:
            if eos_token_id is not None and tok == eos_token_id:
                break
            if tok != pad_token_id:
                cleaned.append(tok)
        texts.append(tokenizer.decode(cleaned, skip_special_tokens=True))
    return texts


def _target_rows(input_ids, attention_mask, cond_seq_mask):
    rows = []
    for ids, valid, cond in zip(input_ids.cpu(), attention_mask.cpu(), cond_seq_mask.cpu()):
        keep = (valid > 0) & (cond == 0)
        rows.append(ids[keep].tolist())
    return rows


@torch.no_grad()
def evaluate_generation(
    *,
    model,
    tokenizer,
    train_config: ELFTrainingConfig,
    sampling_config: SamplingConfig,
    device,
    num_samples: int,
    batch_size: int,
    max_length: int,
    text_encoder_dim: int,
    output_path=None,
    eval_loader=None,
    embedder=None,
    compute_ppl: bool = False,
    ppl_model: str = "gpt2-large",
    ppl_batch_size: int = 4,
    metric_task: str = "auto",
) -> Dict[str, Optional[float]]:
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    eos_token_id = tokenizer.eos_token_id
    model.eval()
    predictions: List[str] = []
    references: List[str] = []

    if eval_loader is None:
        remaining = num_samples
        batch_idx = 0
        while remaining > 0:
            current = min(batch_size, remaining)
            sampling_config.seed = None if sampling_config.seed is None else sampling_config.seed + batch_idx
            latents = generate_latents(
                model,
                shape=(current, max_length, text_encoder_dim),
                train_config=train_config,
                sampling_config=sampling_config,
                device=device,
            )
            token_ids = decode_tokens(
                model,
                latents,
                self_cond_cfg_scale=sampling_config.self_cond_cfg_scale,
            )
            predictions.extend(_decode_rows(tokenizer, token_ids.cpu().tolist(), pad_token_id, eos_token_id))
            remaining -= current
            batch_idx += 1
    else:
        if embedder is None:
            raise ValueError("embedder is required for conditional evaluation")
        seen = 0
        for batch in eval_loader:
            if seen >= num_samples:
                break
            input_ids = batch["input_ids"].to(device)
            encoder_attention_mask = batch["encoder_attention_mask"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            cond_seq_mask = batch["cond_seq_mask"].to(device)
            x0 = embedder(input_ids, encoder_attention_mask)
            latents = generate_latents(
                model,
                shape=x0.shape,
                train_config=train_config,
                sampling_config=sampling_config,
                cond_seq=x0,
                cond_seq_mask=cond_seq_mask,
                attention_mask=attention_mask,
                device=device,
                dtype=x0.dtype,
            )
            token_ids = decode_tokens(
                model,
                latents,
                self_cond_cfg_scale=sampling_config.self_cond_cfg_scale,
                attention_mask=attention_mask,
            )
            pred_rows = _target_rows(token_ids, attention_mask, cond_seq_mask)
            ref_rows = _target_rows(input_ids, attention_mask, cond_seq_mask)
            predictions.extend(_decode_rows(tokenizer, pred_rows, pad_token_id, eos_token_id))
            references.extend(_decode_rows(tokenizer, ref_rows, pad_token_id, eos_token_id))
            seen += input_ids.shape[0]

    if output_path is not None:
        import json
        from pathlib import Path

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for i, pred in enumerate(predictions):
                payload = {"id": i, "prediction": pred}
                if i < len(references):
                    payload["reference"] = references[i]
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    metrics: Dict[str, Optional[float]] = {
        "entropy": unigram_entropy(predictions),
    }
    if compute_ppl:
        metrics["ppl"] = generative_perplexity(
            predictions,
            model_name=ppl_model,
            batch_size=ppl_batch_size,
            device=str(device),
        )
    if references:
        if metric_task in {"auto", "bleu", "translation"}:
            metrics["bleu"] = bleu_score(predictions, references)
        if metric_task in {"auto", "rouge", "summarization"}:
            metrics.update(rouge_scores(predictions, references))
    return metrics
