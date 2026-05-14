from typing import Dict, Optional, Tuple

import torch
from torch import Tensor
import torch.nn.functional as F

from ..config import ELFTrainingConfig
from .model import ELF
from .sampling import add_noise, net_out_to_v_x, sample_timesteps


def sample_cfg_scale(
    batch_size: int,
    *,
    cfg_min: float,
    cfg_max: float,
    device,
    dtype,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Log-uniform CFG scale sampler used for in-context CFG conditioning."""
    u = torch.rand(batch_size, device=device, dtype=dtype, generator=generator)
    a = torch.as_tensor(1.0 + cfg_min, device=device, dtype=dtype)
    b = torch.as_tensor(1.0 + cfg_max, device=device, dtype=dtype)
    return a * torch.exp(u * torch.log(b / a)) - 1.0


def _masked_mean(loss: Tensor, mask: Optional[Tensor]) -> Tensor:
    if mask is None:
        return loss.mean()
    mask = mask.to(device=loss.device, dtype=loss.dtype)
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def _target_loss_mask(
    x0: Tensor,
    attention_mask: Optional[Tensor],
    cond_seq_mask: Optional[Tensor],
) -> Tensor:
    if attention_mask is None:
        mask = torch.ones(x0.shape[:2], device=x0.device, dtype=x0.dtype)
    else:
        mask = attention_mask.to(device=x0.device, dtype=x0.dtype)
    if cond_seq_mask is not None:
        mask = mask * (1.0 - cond_seq_mask.to(device=x0.device, dtype=x0.dtype))
    return mask


def _decoder_loss(
    model: ELF,
    x0: Tensor,
    target_ids: Tensor,
    *,
    attention_mask: Optional[Tensor],
    loss_mask: Tensor,
    config: ELFTrainingConfig,
    self_cond_cfg_scale: Optional[Tensor],
    generator: Optional[torch.Generator],
) -> Tensor:
    batch_size, seq_len, _ = x0.shape
    p_noise = torch.randn(
        batch_size * seq_len,
        device=x0.device,
        dtype=x0.dtype,
        generator=generator,
    )
    p = torch.sigmoid(p_noise * config.decoder_p_std + config.decoder_p_mean)
    p = p.view(batch_size, seq_len, 1)
    decoder_noise = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=generator)
    decoder_noise = decoder_noise * config.decoder_noise_scale
    decoder_z = p * x0 + (1.0 - p) * decoder_noise

    t = torch.ones(batch_size, device=x0.device, dtype=x0.dtype)
    model_input = (
        torch.cat([decoder_z, torch.zeros_like(decoder_z)], dim=-1)
        if config.self_cond_prob > 0
        else decoder_z
    )
    _, logits = model(
        model_input,
        t,
        attention_mask=attention_mask,
        self_cond_cfg_scale=self_cond_cfg_scale,
        decoder_step_active=True,
    )
    if logits is None:
        raise RuntimeError("ELF did not return decoder logits")
    ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),
        target_ids.reshape(-1),
        reduction="none",
    ).view(batch_size, seq_len)
    return _masked_mean(ce, loss_mask)


def _denoiser_loss(
    model: ELF,
    x0: Tensor,
    *,
    attention_mask: Optional[Tensor],
    cond_seq_mask: Optional[Tensor],
    loss_mask: Tensor,
    config: ELFTrainingConfig,
    self_cond_cfg_scale: Optional[Tensor],
    generator: Optional[torch.Generator],
) -> Tensor:
    batch_size = x0.shape[0]
    t = sample_timesteps(
        batch_size,
        p_mean=config.denoiser_p_mean,
        p_std=config.denoiser_p_std,
        schedule=config.time_schedule,
        device=x0.device,
        generator=generator,
    ).to(dtype=x0.dtype)
    noise = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=generator)
    denoiser_z = add_noise(x0, noise, t, config, cond_seq_mask=cond_seq_mask)
    v_target = (x0 - denoiser_z) / torch.clamp(
        1.0 - t.view(batch_size, 1, 1),
        min=config.t_eps,
    )

    model_input = denoiser_z
    if config.self_cond_prob > 0:
        use_self_cond = (
            torch.rand(batch_size, 1, 1, device=x0.device, generator=generator)
            < config.self_cond_prob
        ).to(dtype=x0.dtype)
        with torch.no_grad():
            init_input = torch.cat([denoiser_z, torch.zeros_like(denoiser_z)], dim=-1)
            init_out = model(
                init_input,
                t,
                attention_mask=attention_mask,
                self_cond_cfg_scale=self_cond_cfg_scale,
                decoder_step_active=False,
            )
            _, x_pred_init = net_out_to_v_x(init_out, denoiser_z, t, config.t_eps)
        x_pred_init = x_pred_init * use_self_cond
        if cond_seq_mask is not None:
            cond_mask = cond_seq_mask.to(device=x0.device, dtype=x0.dtype).unsqueeze(-1)
            x_pred_init = torch.where(cond_mask > 0, x0, x_pred_init)
        model_input = torch.cat([denoiser_z, x_pred_init], dim=-1)

    out = model(
        model_input,
        t,
        attention_mask=attention_mask,
        self_cond_cfg_scale=self_cond_cfg_scale,
        decoder_step_active=False,
    )
    v_pred, _ = net_out_to_v_x(out, denoiser_z, t, config.t_eps)
    per_token = (v_pred - v_target).pow(2).mean(dim=-1)
    return _masked_mean(per_token, loss_mask)


def elf_loss(
    model: ELF,
    x0: Tensor,
    target_ids: Tensor,
    *,
    attention_mask: Optional[Tensor] = None,
    cond_seq_mask: Optional[Tensor] = None,
    config: Optional[ELFTrainingConfig] = None,
    branch: Optional[str] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Compute one ELF training loss.

    Args:
        model: ELF model.
        x0: Clean continuous token embeddings, usually from a frozen encoder,
            with shape ``(B, S, C)``.
        target_ids: Ground-truth token ids with shape ``(B, S)``.
        attention_mask: optional valid-token mask, shape ``(B, S)``.
        cond_seq_mask: optional conditional-prefix mask. Positions with value 1
            are kept clean and excluded from target loss.
        config: training hyperparameters.
        branch: ``"denoise"``, ``"decode"``, or ``None`` to sample using
            ``config.decoder_prob``.

    Returns:
        ``(loss, metrics)`` where metrics contains detached ``loss``,
        ``l2_loss`` and ``ce_loss`` entries.
    """
    config = config or ELFTrainingConfig()
    if branch not in {None, "denoise", "decode"}:
        raise ValueError("branch must be None, 'denoise', or 'decode'")

    loss_mask = _target_loss_mask(x0, attention_mask, cond_seq_mask)
    self_cond_cfg_scale = None
    if model.num_self_cond_cfg_tokens > 0:
        self_cond_cfg_scale = sample_cfg_scale(
            x0.shape[0],
            cfg_min=config.self_cond_cfg_min,
            cfg_max=config.self_cond_cfg_max,
            device=x0.device,
            dtype=x0.dtype,
            generator=generator,
        )

    if branch is None:
        branch = (
            "decode"
            if torch.rand((), device=x0.device, generator=generator).item() < config.decoder_prob
            else "denoise"
        )

    if branch == "decode":
        ce = _decoder_loss(
            model,
            x0,
            target_ids,
            attention_mask=attention_mask,
            loss_mask=loss_mask,
            config=config,
            self_cond_cfg_scale=self_cond_cfg_scale,
            generator=generator,
        )
        metrics = {
            "loss": ce.detach(),
            "ce_loss": ce.detach(),
            "l2_loss": torch.zeros((), device=x0.device, dtype=ce.dtype),
        }
        return ce, metrics

    l2 = _denoiser_loss(
        model,
        x0,
        attention_mask=attention_mask,
        cond_seq_mask=cond_seq_mask,
        loss_mask=loss_mask,
        config=config,
        self_cond_cfg_scale=self_cond_cfg_scale,
        generator=generator,
    )
    metrics = {
        "loss": l2.detach(),
        "ce_loss": torch.zeros((), device=x0.device, dtype=l2.dtype),
        "l2_loss": l2.detach(),
    }
    return l2, metrics
