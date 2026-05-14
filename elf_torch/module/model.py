from typing import Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..config import ELFConfig
from .layers import (
    Attention,
    BottleneckTextProj,
    FinalLayer,
    RMSNorm,
    SwiGLUFFN,
    TextRotaryEmbedding,
    TimestepEmbedder,
    _init_xavier,
)


class ELFBlock(nn.Module):
    """Transformer block used by ELF."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.attn = Attention(
            hidden_size,
            num_heads,
            qkv_bias=True,
            qk_norm=True,
            attn_dropout=attn_dropout,
            proj_dropout=proj_dropout,
        )
        self.norm2 = RMSNorm(hidden_size)
        self.mlp = SwiGLUFFN(
            hidden_size,
            int(hidden_size * mlp_ratio),
            dropout=proj_dropout,
        )

    def forward(
        self,
        x: Tensor,
        rope: Optional[TextRotaryEmbedding] = None,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        x = x + self.attn(self.norm1(x), rope=rope, attention_mask=attention_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class ELF(nn.Module):
    """Embedded Language Flow model.

    The model predicts clean continuous embeddings for denoising and, when
    ``decoder_step_active`` is set, also returns token logits through a shared
    decoder head for the final discretization step.
    """

    def __init__(
        self,
        text_encoder_dim: int,
        max_length: int,
        hidden_size: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        bottleneck_dim: int = 128,
        num_time_tokens: int = 4,
        num_self_cond_cfg_tokens: int = 4,
        num_model_mode_tokens: int = 4,
        vocab_size: int = 32128,
    ) -> None:
        super().__init__()
        self.text_encoder_dim = text_encoder_dim
        self.max_length = max_length
        self.hidden_size = hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.num_time_tokens = num_time_tokens
        self.num_self_cond_cfg_tokens = num_self_cond_cfg_tokens
        self.num_model_mode_tokens = num_model_mode_tokens
        self.vocab_size = vocab_size

        if num_time_tokens <= 0:
            raise ValueError("num_time_tokens must be positive")

        self.self_cond_proj = nn.Linear(text_encoder_dim * 2, text_encoder_dim)
        self.text_proj = BottleneckTextProj(text_encoder_dim, hidden_size, bottleneck_dim)

        self.t_embedder = TimestepEmbedder(hidden_size)
        self.t_emb_tokens = nn.Parameter(torch.empty(1, num_time_tokens, hidden_size))

        if num_self_cond_cfg_tokens > 0:
            self.self_cond_cfg_embedder = TimestepEmbedder(hidden_size)
            self.self_cond_cfg_tokens = nn.Parameter(
                torch.empty(1, num_self_cond_cfg_tokens, hidden_size)
            )
        else:
            self.self_cond_cfg_embedder = None
            self.self_cond_cfg_tokens = None

        if num_model_mode_tokens > 0:
            self.mode_tokens = nn.Parameter(torch.empty(1, num_model_mode_tokens, hidden_size))
        else:
            self.mode_tokens = None

        self.blocks = nn.ModuleList(
            [
                ELFBlock(
                    hidden_size,
                    num_heads,
                    mlp_ratio=mlp_ratio,
                    attn_dropout=attn_dropout if depth // 4 <= i < (depth // 4) * 3 else 0.0,
                    proj_dropout=proj_dropout if depth // 4 <= i < (depth // 4) * 3 else 0.0,
                )
                for i in range(depth)
            ]
        )

        self.decoder_proj = nn.Linear(hidden_size, text_encoder_dim)
        self.unembed = nn.Linear(text_encoder_dim, vocab_size)
        self.final_layer = FinalLayer(hidden_size, text_encoder_dim)

        self.apply(_init_xavier)
        nn.init.normal_(self.t_emb_tokens, std=0.02)
        if self.self_cond_cfg_tokens is not None:
            nn.init.normal_(self.self_cond_cfg_tokens, std=0.02)
        if self.mode_tokens is not None:
            nn.init.normal_(self.mode_tokens, std=0.02)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    @classmethod
    def from_config(cls, config: ELFConfig) -> "ELF":
        return cls(**config.__dict__)

    def _prefix_from_embedding(self, base_tokens: Tensor, embedding: Tensor) -> Tensor:
        return base_tokens.to(embedding.dtype) + embedding[:, None, :]

    def build_context(
        self,
        t: Tensor,
        self_cond_cfg_scale: Optional[Tensor] = None,
    ) -> list[Tensor]:
        prefix_tokens = [
            self._prefix_from_embedding(
                self.t_emb_tokens.expand(t.shape[0], -1, -1),
                self.t_embedder(t),
            )
        ]

        if (
            self_cond_cfg_scale is not None
            and self.self_cond_cfg_tokens is not None
            and self.self_cond_cfg_embedder is not None
        ):
            prefix_tokens.append(
                self._prefix_from_embedding(
                    self.self_cond_cfg_tokens.expand(t.shape[0], -1, -1),
                    self.self_cond_cfg_embedder(self_cond_cfg_scale),
                )
            )
        return prefix_tokens

    def _active_gate(self, decoder_step_active, batch_size: int, device, dtype) -> Tensor:
        if decoder_step_active is None:
            return torch.zeros(batch_size, 1, 1, device=device, dtype=dtype)
        if isinstance(decoder_step_active, bool):
            value = 1.0 if decoder_step_active else 0.0
            return torch.full((batch_size, 1, 1), value, device=device, dtype=dtype)
        gate = decoder_step_active.to(device=device, dtype=dtype)
        if gate.ndim == 0:
            gate = gate.expand(batch_size)
        return gate.view(batch_size, 1, 1)

    def forward(
        self,
        x: Tensor,
        t: Tensor,
        attention_mask: Optional[Tensor] = None,
        self_cond_cfg_scale: Optional[Tensor] = None,
        decoder_step_active: Optional[Tensor | bool] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Run ELF.

        Args:
            x: ``(B, S, C)`` embeddings or ``(B, S, 2C)`` concatenated
                ``[z_t, self_condition]``.
            t: ``(B,)`` timesteps in ``[0, 1]``.
            attention_mask: optional ``(B, S)`` mask where 1 marks valid tokens.
            self_cond_cfg_scale: optional ``(B,)`` self-conditioning CFG scale.
            decoder_step_active: when set, enables the final token decoder head.

        Returns:
            ``(x_pred, decoder_logits)``. ``decoder_logits`` is ``None`` unless
            ``decoder_step_active`` is provided.
        """
        if x.shape[-1] == 2 * self.text_encoder_dim:
            x = self.self_cond_proj(x)
        elif x.shape[-1] != self.text_encoder_dim:
            raise ValueError(
                f"Expected last dim {self.text_encoder_dim} or "
                f"{2 * self.text_encoder_dim}, got {x.shape[-1]}"
            )

        batch_size = x.shape[0]
        x = self.text_proj(x)

        model_mode_offset = 0
        if self.mode_tokens is not None:
            gate = self._active_gate(decoder_step_active, batch_size, x.device, x.dtype)
            mode_tokens = self.mode_tokens.expand(batch_size, -1, -1).to(x.dtype) * gate
            x = torch.cat([mode_tokens, x], dim=1)
            model_mode_offset = mode_tokens.shape[1]
            if attention_mask is not None:
                mode_mask = torch.ones(
                    batch_size,
                    model_mode_offset,
                    device=attention_mask.device,
                    dtype=attention_mask.dtype,
                )
                attention_mask = torch.cat([mode_mask, attention_mask], dim=1)

        context = self.build_context(t, self_cond_cfg_scale)
        prefix_len = sum(tokens.shape[1] for tokens in context)
        if prefix_len:
            prefix = torch.cat(context, dim=1).to(x.dtype)
            x = torch.cat([prefix, x], dim=1)
            if attention_mask is not None:
                prefix_mask = torch.ones(
                    batch_size,
                    prefix_len,
                    device=attention_mask.device,
                    dtype=attention_mask.dtype,
                )
                attention_mask = torch.cat([prefix_mask, attention_mask], dim=1)

        rope = TextRotaryEmbedding(
            dim=self.hidden_size // self.num_heads,
            max_length=self.max_length,
            num_empty_tokens=prefix_len + model_mode_offset,
        ).to(device=x.device, dtype=x.dtype)

        for block in self.blocks:
            x = block(x, rope=rope, attention_mask=attention_mask)

        x = x[:, prefix_len + model_mode_offset :]

        decoder_logits = None
        if decoder_step_active is not None:
            logits = self.unembed(F.gelu(self.decoder_proj(x)))
            gate = self._active_gate(decoder_step_active, batch_size, x.device, logits.dtype)
            decoder_logits = logits * gate

        x_pred = self.final_layer(x)
        return x_pred, decoder_logits


def ELF_B(**kwargs) -> ELF:
    return ELF(depth=12, hidden_size=768, num_heads=12, **kwargs)


def ELF_M(**kwargs) -> ELF:
    return ELF(depth=24, hidden_size=1056, num_heads=16, **kwargs)


def ELF_L(**kwargs) -> ELF:
    return ELF(depth=32, hidden_size=1280, num_heads=16, **kwargs)


ELF_MODELS = {
    "ELF-B": ELF_B,
    "ELF-M": ELF_M,
    "ELF-L": ELF_L,
}
