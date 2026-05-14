# elf_torch

Compact PyTorch implementation of the ELF paper's core model and algorithms.

The low-level loss still accepts clean continuous token embeddings, but the
top-level `train.py` mirrors the official implementation: it reads token ids and
uses a frozen T5 encoder to produce embeddings on the fly.

Main entry points:

- `ELF`, `ELF_B`, `ELF_M`, `ELF_L`: model constructors
- `FrozenT5Embedder`: frozen T5 encoder wrapper
- `elf_loss`: denoising/decoding training objective
- `generate_latents`: ODE/SDE Flow Matching sampler
- `decode_tokens`: final `t=1` discretization
- `ExponentialMovingAverage`: EMA weight tracking for eval/inference
- `Muon`: Muon-style optimizer

Command-line entry points:

- `python -m elf_torch.train --config elf_torch/config/train_owt_elf_b.yml`
- `python -m elf_torch.inference --checkpoint outputs/elf_b_owt`

The implementation mirrors the official JAX structure:

- prefix time tokens and self-conditioning CFG tokens
- optional model-mode tokens for decode mode
- bottleneck text projection
- clean-embedding (`x`) prediction converted to velocity
- final-step decoder head sharing the Transformer body
