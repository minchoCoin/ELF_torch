Unofficial implementation of ELF with PyTorch.

This repository contains a compact PyTorch port of the core ideas from
`ELF: Embedded Language Flows`:

- continuous embedding-space denoising with Flow Matching
- shared denoiser/decoder ELF Transformer
- final-step token decoding through an unembedding head
- ODE/SDE-style samplers with self-conditioning CFG inputs

The official JAX/TPU code and paper sources are kept out of version control by
`.gitignore`; the PyTorch implementation lives in `elf_torch`.
Model code is under `elf_torch/module`, and dataclass configs are under
`elf_torch/config`.

## Minimal Usage

```bash
python -m elf_torch.train \
    --config elf_torch/config/train_owt_elf_b.yml
```

The training script follows the official implementation style: datasets provide
pre-tokenized `input_ids` (and optional `condition_input_ids`), then a frozen T5
encoder computes clean embeddings on the fly during each training step.

Training supports Muon/AdamW, EMA weights, YAML config, auto-resume from
`output_dir/latest.pt`, LR warmup/schedules, checkpointing, and optional
generation eval.

For a local smoke run without a dataset:

```bash
python -m elf_torch.train \
    --synthetic_examples 8 \
    --max_length 64 \
    --batch_size 2 \
    --epochs 1 \
    --output_dir outputs/smoke
```

## Tokenizing Raw Text

Raw text datasets such as FineWeb-Edu must be tokenized before training. For a
streaming dataset, write JSONL shards:

```bash
python -m elf_torch.tokenize \
    --dataset HuggingFaceFW/fineweb-edu \
    --split train \
    --text_column text \
    --tokenizer google-t5/t5-small \
    --max_length 1024 \
    --max_tokens 100000000 \
    --streaming \
    --pack \
    --output data/fineweb_edu_t5_jsonl
```

Then train on the shard directory:

```bash
python -m elf_torch.train \
    --data data/fineweb_edu_t5_jsonl \
    --encoder_model google-t5/t5-small \
    --max_length 1024 \
    --output_dir outputs/fineweb_edu_elf
```

For smaller non-streaming datasets, omit `--streaming`; the script saves a
`datasets.save_to_disk` Arrow dataset by default.

Conditional source/target datasets can be tokenized by naming the columns:

```bash
python -m elf_torch.tokenize \
    --dataset wmt14 \
    --dataset_config de-en \
    --split train \
    --source_column de \
    --target_column en \
    --tokenizer google-t5/t5-small \
    --max_source_length 64 \
    --max_target_length 64 \
    --format jsonl \
    --output data/wmt14_de_en_t5_jsonl
```

Run inference from a checkpoint directory; EMA weights are used by default when
available:

```bash
python -m elf_torch.inference \
    --checkpoint outputs/elf_b_owt \
    --output outputs/generated_tokens.jsonl \
    --steps 32 \
    --sampler sde
```

Conditional inference with a model trained on `condition_input_ids`/`input_ids`
data:

```bash
python -m elf_torch.inference \
    --checkpoint outputs/wmt14_elf \
    --prompt "Ein Mann fährt mit dem Fahrrad." \
    --max_input_length 64 \
    --target_length 64 \
    --steps 64 \
    --sampler ode \
    --output outputs/conditional_generated.jsonl
```

For multiple prompts, put one prompt per line and pass `--prompt_file`.

To show decoded text in a live window while inference runs:

```bash
python -m elf_torch.inference \
    --checkpoint outputs/wmt14_elf \
    --prompt_file prompts.txt \
    --max_input_length 64 \
    --target_length 64 \
    --live_window \
    --keep_live_window
```

To watch how the decoded text changes at every denoising step, add
`--live_step_preview`:

```bash
python -m elf_torch.inference \
    --checkpoint outputs/wmt14_elf \
    --prompt "Ein Mann fährt mit dem Fahrrad." \
    --max_input_length 64 \
    --target_length 64 \
    --steps 16 \
    --live_step_preview \
    --keep_live_window
```

This decodes the whole current latent after each step, so it is much slower than
normal inference and the reported generation time includes preview decoding.
Use `--live_step_interval 4` to preview every 4 denoising steps instead.

Example eval during training:

```bash
python -m elf_torch.train \
    --config elf_torch/config/train_owt_elf_b.yml \
    --eval_every 1000 \
    --eval_samples 128 \
    --compute_ppl
```
