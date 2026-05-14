from typing import Callable, Optional, Tuple

import torch
from torch import Tensor

from ..config import ELFTrainingConfig, SamplingConfig
from .model import ELF


def sample_timesteps(
    batch_size: int,
    *,
    p_mean: float = -1.5,
    p_std: float = 0.8,
    schedule: str = "logit_normal",
    device=None,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    if schedule == "logit_normal":
        z = torch.randn(batch_size, device=device, generator=generator) * p_std + p_mean
        return torch.sigmoid(z)
    if schedule == "uniform":
        return torch.rand(batch_size, device=device, generator=generator)
    raise ValueError(f"Unknown timestep schedule: {schedule}")


def get_sampling_steps(
    n_steps: int,
    *,
    schedule: str = "logit_normal",
    p_mean: float = -1.5,
    p_std: float = 0.8,
    device=None,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    if schedule == "uniform":
        return torch.linspace(0.0, 1.0, n_steps + 1, device=device)
    if schedule == "logit_normal":
        if n_steps == 1:
            middle = torch.empty(0, device=device)
        else:
            middle = sample_timesteps(
                n_steps - 1,
                p_mean=p_mean,
                p_std=p_std,
                schedule=schedule,
                device=device,
                generator=generator,
            ).sort().values
        return torch.cat([torch.zeros(1, device=device), middle, torch.ones(1, device=device)])
    raise ValueError(f"Unknown timestep schedule: {schedule}")


def add_noise(
    x0: Tensor,
    noise: Tensor,
    t: Tensor,
    config: ELFTrainingConfig,
    cond_seq_mask: Optional[Tensor] = None,
) -> Tensor:
    t_expanded = t.view(-1, 1, 1)
    z = t_expanded * x0 + (1.0 - t_expanded) * noise * config.denoiser_noise_scale
    if cond_seq_mask is not None:
        mask = _expand_mask(cond_seq_mask, z)
        z = torch.where(mask > 0, x0, z)
    return z


def net_out_to_v_x(net_out, z: Tensor, t: Tensor, t_eps: float = 5e-2) -> Tuple[Tensor, Tensor]:
    if isinstance(net_out, tuple):
        net_out = net_out[0]
    x = net_out
    denom = torch.clamp(1.0 - t.view(-1, 1, 1), min=t_eps)
    v = (x - z) / denom
    return v, x


def restore_cond(z_updated: Tensor, cond_seq: Optional[Tensor], cond_seq_mask: Optional[Tensor]) -> Tensor:
    if cond_seq is None or cond_seq_mask is None:
        return z_updated
    mask = _expand_mask(cond_seq_mask, z_updated)
    return torch.where(mask > 0, cond_seq, z_updated)


def restore_vx(
    v: Tensor,
    x: Tensor,
    cond_seq: Optional[Tensor],
    cond_seq_mask: Optional[Tensor],
) -> Tuple[Tensor, Tensor]:
    if cond_seq is None or cond_seq_mask is None:
        return v, x
    x = restore_cond(x, cond_seq, cond_seq_mask)
    v = restore_cond(v, torch.zeros_like(cond_seq), cond_seq_mask)
    return v, x


def _expand_mask(mask: Tensor, target: Tensor) -> Tensor:
    while mask.ndim < target.ndim:
        mask = mask.unsqueeze(-1)
    return mask.to(device=target.device, dtype=target.dtype)


def _scale_batch(value: float, batch_size: int, device, dtype) -> Tensor:
    return torch.full((batch_size,), float(value), device=device, dtype=dtype)


@torch.no_grad()
def forward_sample(
    model: ELF,
    z: Tensor,
    t: Tensor,
    x_pred_prev: Optional[Tensor],
    *,
    train_config: ELFTrainingConfig,
    cfg_scale: float = 1.0,
    self_cond_cfg_scale: float = 1.0,
    cond_seq: Optional[Tensor] = None,
    cond_seq_mask: Optional[Tensor] = None,
    attention_mask: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Forward pass used by sampling, including self-conditioning and CFG."""

    def _single(z_in: Tensor, cond_prev: Optional[Tensor], cond_prefix: Optional[Tensor]):
        if train_config.self_cond_prob > 0:
            if cond_prev is None:
                cond_prev = torch.zeros_like(z_in)
            model_input = torch.cat([z_in, cond_prev], dim=-1)
        else:
            model_input = z_in
        sc = _scale_batch(self_cond_cfg_scale, z_in.shape[0], z_in.device, z_in.dtype)
        out = model(
            model_input,
            t,
            attention_mask=attention_mask,
            self_cond_cfg_scale=sc,
            decoder_step_active=False,
        )
        v, x = net_out_to_v_x(out, z_in, t, train_config.t_eps)
        return restore_vx(v, x, cond_prefix, cond_seq_mask)

    v_cond, x_cond = _single(z, x_pred_prev, cond_seq)
    if cfg_scale == 1.0 or cond_seq is None or cond_seq_mask is None:
        return v_cond, x_cond

    zeros = torch.zeros_like(cond_seq)
    z_uncond = restore_cond(z, zeros, cond_seq_mask)
    prev_uncond = None if x_pred_prev is None else restore_cond(x_pred_prev, zeros, cond_seq_mask)
    v_uncond, x_uncond = _single(z_uncond, prev_uncond, zeros)

    v = v_uncond + cfg_scale * (v_cond - v_uncond)
    x = x_uncond + cfg_scale * (x_cond - x_uncond)
    return restore_vx(v, x, cond_seq, cond_seq_mask)


@torch.no_grad()
def ode_step(
    model: ELF,
    z: Tensor,
    t: Tensor,
    t_next: Tensor,
    x_pred_prev: Optional[Tensor],
    *,
    train_config: ELFTrainingConfig,
    sampling_config: SamplingConfig,
    cond_seq: Optional[Tensor] = None,
    cond_seq_mask: Optional[Tensor] = None,
    attention_mask: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    t_batch = _scale_batch(float(t), z.shape[0], z.device, z.dtype)
    v_pred, x_pred = forward_sample(
        model,
        z,
        t_batch,
        x_pred_prev,
        train_config=train_config,
        cfg_scale=sampling_config.cfg_scale,
        self_cond_cfg_scale=sampling_config.self_cond_cfg_scale,
        cond_seq=cond_seq,
        cond_seq_mask=cond_seq_mask,
        attention_mask=attention_mask,
    )
    return z + (t_next - t) * v_pred, x_pred


@torch.no_grad()
def sde_step(
    model: ELF,
    z: Tensor,
    t: Tensor,
    t_next: Tensor,
    x_pred_prev: Optional[Tensor],
    *,
    train_config: ELFTrainingConfig,
    sampling_config: SamplingConfig,
    cond_seq: Optional[Tensor] = None,
    cond_seq_mask: Optional[Tensor] = None,
    attention_mask: Optional[Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Tensor]:
    h = t_next - t
    alpha = torch.clamp(1.0 - sampling_config.sde_gamma * h, min=0.0, max=1.0)
    t_back = alpha * t
    eps = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=generator)
    eps = eps * train_config.denoiser_noise_scale
    z_back = restore_cond(alpha * z + (1.0 - alpha) * eps, cond_seq, cond_seq_mask)
    t_batch = _scale_batch(float(t_back), z.shape[0], z.device, z.dtype)
    v_pred, x_pred = forward_sample(
        model,
        z_back,
        t_batch,
        x_pred_prev,
        train_config=train_config,
        cfg_scale=sampling_config.cfg_scale,
        self_cond_cfg_scale=sampling_config.self_cond_cfg_scale,
        cond_seq=cond_seq,
        cond_seq_mask=cond_seq_mask,
        attention_mask=attention_mask,
    )
    return z_back + (t_next - t_back) * v_pred, x_pred


@torch.no_grad()
def generate_latents(
    model: ELF,
    shape: tuple[int, int, int],
    *,
    train_config: Optional[ELFTrainingConfig] = None,
    sampling_config: Optional[SamplingConfig] = None,
    cond_seq: Optional[Tensor] = None,
    cond_seq_mask: Optional[Tensor] = None,
    attention_mask: Optional[Tensor] = None,
    device=None,
    dtype: torch.dtype = torch.float32,
    step_callback: Optional[Callable[[int, int, Tensor], None]] = None,
) -> Tensor:
    train_config = train_config or ELFTrainingConfig()
    sampling_config = sampling_config or SamplingConfig()
    device = device or next(model.parameters()).device

    generator = None
    if sampling_config.seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(sampling_config.seed)

    z = torch.randn(shape, device=device, dtype=dtype, generator=generator)
    z = z * train_config.denoiser_noise_scale
    z = restore_cond(z, cond_seq, cond_seq_mask)
    x_pred = restore_cond(torch.zeros_like(z), cond_seq, cond_seq_mask)

    t_steps = get_sampling_steps(
        sampling_config.num_sampling_steps,
        schedule=sampling_config.time_schedule,
        p_mean=train_config.denoiser_p_mean,
        p_std=train_config.denoiser_p_std,
        device=device,
        generator=generator,
    ).to(dtype=dtype)
    total_steps = len(t_steps) - 1

    for i in range(max(0, len(t_steps) - 2)):
        if sampling_config.sampling_method == "sde":
            z, x_pred = sde_step(
                model,
                z,
                t_steps[i],
                t_steps[i + 1],
                x_pred,
                train_config=train_config,
                sampling_config=sampling_config,
                cond_seq=cond_seq,
                cond_seq_mask=cond_seq_mask,
                attention_mask=attention_mask,
                generator=generator,
            )
        elif sampling_config.sampling_method == "ode":
            z, x_pred = ode_step(
                model,
                z,
                t_steps[i],
                t_steps[i + 1],
                x_pred,
                train_config=train_config,
                sampling_config=sampling_config,
                cond_seq=cond_seq,
                cond_seq_mask=cond_seq_mask,
                attention_mask=attention_mask,
            )
        else:
            raise ValueError(f"Unknown sampling method: {sampling_config.sampling_method}")
        if step_callback is not None:
            step_callback(i + 1, total_steps, z)

    z, _ = ode_step(
        model,
        z,
        t_steps[-2],
        t_steps[-1],
        x_pred,
        train_config=train_config,
        sampling_config=sampling_config,
        cond_seq=cond_seq,
        cond_seq_mask=cond_seq_mask,
        attention_mask=attention_mask,
    )
    if step_callback is not None:
        step_callback(total_steps, total_steps, z)
    return z


@torch.no_grad()
def decode_tokens(
    model: ELF,
    z: Tensor,
    *,
    self_cond_cfg_scale: float = 1.0,
    attention_mask: Optional[Tensor] = None,
) -> Tensor:
    t = torch.ones(z.shape[0], device=z.device, dtype=z.dtype)
    sc = torch.full((z.shape[0],), self_cond_cfg_scale, device=z.device, dtype=z.dtype)
    model_input = torch.cat([z, torch.zeros_like(z)], dim=-1)
    _, logits = model(
        model_input,
        t,
        attention_mask=attention_mask,
        self_cond_cfg_scale=sc,
        decoder_step_active=True,
    )
    if logits is None:
        raise RuntimeError("Decoder logits were not produced")
    return logits.argmax(dim=-1)
