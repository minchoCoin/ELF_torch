from dataclasses import dataclass
from typing import Literal, Optional


@dataclass
class ELFConfig:
    """Model architecture configuration."""

    text_encoder_dim: int = 512
    max_length: int = 1024
    hidden_size: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    attn_dropout: float = 0.0
    proj_dropout: float = 0.0
    bottleneck_dim: int = 128
    num_time_tokens: int = 4
    num_self_cond_cfg_tokens: int = 4
    num_model_mode_tokens: int = 4
    vocab_size: int = 32128


@dataclass
class ELFTrainingConfig:
    """Training hyperparameters for the ELF denoise/decode objectives."""

    denoiser_p_mean: float = -1.5
    denoiser_p_std: float = 0.8
    denoiser_noise_scale: float = 2.0
    t_eps: float = 5e-2
    time_schedule: Literal["logit_normal", "uniform"] = "logit_normal"
    decoder_prob: float = 0.2
    decoder_noise_scale: float = 5.0
    decoder_p_mean: float = 0.8
    decoder_p_std: float = 0.8
    self_cond_prob: float = 0.5
    self_cond_cfg_min: float = 0.5
    self_cond_cfg_max: float = 5.0
    encoder_model_name: str = "google-t5/t5-small"
    latent_mean: float = 0.0
    latent_std: float = 0.2
    pad_token: Literal["pad", "eos"] = "pad"


@dataclass
class SamplingConfig:
    """Sampling configuration for ELF generation."""

    sampling_method: Literal["ode", "sde"] = "sde"
    num_sampling_steps: int = 32
    cfg_scale: float = 1.0
    self_cond_cfg_scale: float = 3.0
    time_schedule: Literal["logit_normal", "uniform"] = "logit_normal"
    sde_gamma: float = 1.5
    seed: Optional[int] = None
