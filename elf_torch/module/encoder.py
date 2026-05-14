from typing import Optional, Tuple

import torch
from torch import Tensor, nn
from transformers import AutoTokenizer, T5EncoderModel


def build_self_attn_cond_masks(is_cond: Tensor, is_valid: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Build the same condition/valid masks used by the official ELF code.

    ``encoder_attention_mask`` is a 3D self-attention mask: conditioning tokens
    see conditioning tokens, while target tokens see every valid token.
    """
    is_cond = is_cond.bool()
    is_valid = is_valid.bool()
    encoder_attention_mask = (
        (is_cond[:, :, None] & is_cond[:, None, :])
        | (~is_cond[:, :, None] & is_valid[:, None, :])
    ).float()
    attention_mask = is_valid.float()
    cond_seq_mask = is_cond.float()
    return encoder_attention_mask, attention_mask, cond_seq_mask


class FrozenT5Embedder(nn.Module):
    """Frozen T5 encoder used to produce ELF clean embeddings on the fly."""

    def __init__(
        self,
        model_name: str = "google-t5/t5-small",
        *,
        latent_mean: float = 0.0,
        latent_std: float = 0.2,
        torch_dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.encoder = T5EncoderModel.from_pretrained(model_name, torch_dtype=torch_dtype)
        self.encoder.eval()
        self.encoder.requires_grad_(False)
        self.latent_mean = latent_mean
        self.latent_std = latent_std
        self.d_model = self.encoder.config.d_model

    @torch.no_grad()
    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        latents = outputs.last_hidden_state
        return (latents - self.latent_mean) / self.latent_std


def load_t5_tokenizer(model_name: str = "google-t5/t5-small"):
    return AutoTokenizer.from_pretrained(model_name)
