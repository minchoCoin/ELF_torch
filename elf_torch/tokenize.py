import argparse
import json
from pathlib import Path
from typing import Iterable, Iterator, List, Optional

from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tokenize raw text datasets for ELF training")
    parser.add_argument("--dataset", type=str, required=True, help="HF dataset id or local dataset path")
    parser.add_argument("--dataset_config", type=str, default=None, help="Optional HF dataset config/name")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--text_column", type=str, default="text")
    parser.add_argument("--source_column", type=str, default=None, help="Conditional source/prompt column")
    parser.add_argument("--target_column", type=str, default=None, help="Conditional target/output column")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default="google-t5/t5-small")
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--max_source_length", type=int, default=None)
    parser.add_argument("--max_target_length", type=int, default=None)
    parser.add_argument("--min_length", type=int, default=1)
    parser.add_argument("--append_eos", action="store_true")
    parser.add_argument("--pack", action="store_true", help="Concatenate documents and emit fixed-length chunks")
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--num_proc", type=int, default=1, help="Non-streaming map workers")
    parser.add_argument("--num_examples", type=int, default=None, help="Stop after N output examples")
    parser.add_argument("--max_tokens", type=int, default=None, help="Stop after writing this many training tokens")
    parser.add_argument("--shard_size", type=int, default=100_000, help="JSONL examples per streaming shard")
    parser.add_argument("--format", choices=["auto", "arrow", "jsonl"], default="auto")
    return parser.parse_args()


def load_raw_dataset(args):
    from datasets import load_dataset, load_from_disk

    if Path(args.dataset).exists():
        try:
            return load_from_disk(args.dataset)
        except Exception:
            pass
    return load_dataset(
        args.dataset,
        args.dataset_config,
        split=args.split,
        streaming=args.streaming,
    )


def encode_text(tokenizer, text: str, *, max_length: int, append_eos: bool) -> List[int]:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if append_eos and tokenizer.eos_token_id is not None:
        ids.append(tokenizer.eos_token_id)
    return ids[:max_length]


def iter_tokenized(
    rows: Iterable[dict],
    tokenizer,
    *,
    text_column: str,
    max_length: int,
    min_length: int,
    append_eos: bool,
    pack: bool,
    source_column: Optional[str] = None,
    target_column: Optional[str] = None,
    max_source_length: Optional[int] = None,
    max_target_length: Optional[int] = None,
) -> Iterator[dict]:
    if source_column or target_column:
        if not (source_column and target_column):
            raise ValueError("--source_column and --target_column must be provided together")
        if pack:
            raise ValueError("--pack is only supported for unconditional text tokenization")
        source_max = max_source_length or max_length
        target_max = max_target_length or max_length
        for row in rows:
            source = row.get(source_column)
            target = row.get(target_column)
            if source is None or target is None:
                continue
            source_ids = encode_text(
                tokenizer,
                str(source),
                max_length=source_max,
                append_eos=append_eos,
            )
            target_ids = encode_text(
                tokenizer,
                str(target),
                max_length=target_max,
                append_eos=append_eos,
            )
            if len(target_ids) >= min_length and len(source_ids) > 0:
                yield {"condition_input_ids": source_ids, "input_ids": target_ids}
        return

    if pack:
        buffer: List[int] = []
        for row in rows:
            text = row.get(text_column)
            if text is None:
                continue
            ids = tokenizer(str(text), add_special_tokens=False)["input_ids"]
            if append_eos and tokenizer.eos_token_id is not None:
                ids.append(tokenizer.eos_token_id)
            buffer.extend(ids)
            while len(buffer) >= max_length:
                yield {"input_ids": buffer[:max_length]}
                buffer = buffer[max_length:]
        if len(buffer) >= min_length:
            yield {"input_ids": buffer[:max_length]}
        return

    for row in rows:
        text = row.get(text_column)
        if text is None:
            continue
        ids = encode_text(tokenizer, str(text), max_length=max_length, append_eos=append_eos)
        if len(ids) >= min_length:
            yield {"input_ids": ids}


def save_streaming_jsonl(
    examples: Iterable[dict],
    output: str,
    *,
    shard_size: int,
    num_examples: Optional[int],
    max_tokens: Optional[int],
    min_length: int,
) -> tuple[int, int]:
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    token_count = 0
    shard_idx = 0
    f = None
    try:
        for ex in examples:
            if num_examples is not None and count >= num_examples:
                break
            ids = ex.get("input_ids", [])
            cond_ids = ex.get("condition_input_ids", [])
            if max_tokens is not None:
                remaining = max_tokens - token_count
                if remaining <= 0:
                    break
                total_len = len(ids) + len(cond_ids)
                if total_len > remaining:
                    if cond_ids:
                        target_remaining = remaining - len(cond_ids)
                        if target_remaining <= 0:
                            break
                        ids = ids[:target_remaining]
                    else:
                        ids = ids[:remaining]
                    if len(ids) < min_length:
                        break
                    ex = dict(ex)
                    ex["input_ids"] = ids
            if count % shard_size == 0:
                if f is not None:
                    f.close()
                shard_path = out_dir / f"tokens-{shard_idx:05d}.jsonl"
                f = shard_path.open("w", encoding="utf-8")
                shard_idx += 1
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            count += 1
            token_count += len(ids) + len(cond_ids)
    finally:
        if f is not None:
            f.close()
    return count, token_count


def save_non_streaming_arrow(args, dataset, tokenizer) -> int:
    remove_columns = list(dataset.column_names)

    def encode_batch(batch):
        output = {"input_ids": []}
        conditional = args.source_column is not None or args.target_column is not None
        if conditional:
            if not (args.source_column and args.target_column):
                raise ValueError("--source_column and --target_column must be provided together")
            output["condition_input_ids"] = []
            source_max = args.max_source_length or args.max_length
            target_max = args.max_target_length or args.max_length
            for source, target in zip(batch[args.source_column], batch[args.target_column]):
                output["condition_input_ids"].append(
                    encode_text(tokenizer, str(source), max_length=source_max, append_eos=args.append_eos)
                )
                output["input_ids"].append(
                    encode_text(tokenizer, str(target), max_length=target_max, append_eos=args.append_eos)
                )
        else:
            for text in batch[args.text_column]:
                ids = encode_text(
                    tokenizer,
                    str(text),
                    max_length=args.max_length,
                    append_eos=args.append_eos,
                )
                output["input_ids"].append(ids)
        return output

    ds = dataset.map(
        encode_batch,
        batched=True,
        num_proc=max(1, args.num_proc),
        remove_columns=remove_columns,
        desc="Tokenizing",
    )
    if args.min_length > 1:
        ds = ds.filter(lambda ex: len(ex["input_ids"]) >= args.min_length, num_proc=max(1, args.num_proc))
    if args.num_examples is not None:
        ds = ds.select(range(min(args.num_examples, len(ds))))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(args.output)
    return len(ds)


def save_non_streaming_jsonl(args, dataset, tokenizer) -> tuple[int, int]:
    examples = iter_tokenized(
        dataset,
        tokenizer,
        text_column=args.text_column,
        max_length=args.max_length,
        min_length=args.min_length,
        append_eos=args.append_eos,
        pack=args.pack,
        source_column=args.source_column,
        target_column=args.target_column,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
    )
    return save_streaming_jsonl(
        examples,
        args.output,
        shard_size=args.shard_size,
        num_examples=args.num_examples,
        max_tokens=args.max_tokens,
        min_length=args.min_length,
    )


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    dataset = load_raw_dataset(args)
    output_format = args.format
    if output_format == "auto":
        output_format = "jsonl" if args.streaming or args.pack else "arrow"

    if args.streaming:
        examples = iter_tokenized(
            dataset,
            tokenizer,
            text_column=args.text_column,
            max_length=args.max_length,
            min_length=args.min_length,
            append_eos=args.append_eos,
            pack=args.pack,
            source_column=args.source_column,
            target_column=args.target_column,
            max_source_length=args.max_source_length,
            max_target_length=args.max_target_length,
        )
        count, token_count = save_streaming_jsonl(
            examples,
            args.output,
            shard_size=args.shard_size,
            num_examples=args.num_examples,
            max_tokens=args.max_tokens,
            min_length=args.min_length,
        )
    elif output_format == "jsonl":
        count, token_count = save_non_streaming_jsonl(args, dataset, tokenizer)
    else:
        if args.max_tokens is not None:
            raise ValueError("--max_tokens is supported for JSONL/streaming output; use --streaming or --format jsonl")
        if args.pack:
            raise ValueError("--pack currently writes JSONL; use --format jsonl")
        count = save_non_streaming_arrow(args, dataset, tokenizer)
        token_count = sum(len(ids) for ids in dataset["input_ids"]) if "input_ids" in dataset.column_names else 0

    print(f"Saved {count} tokenized examples ({token_count} tokens) to {args.output}")


if __name__ == "__main__":
    main()
