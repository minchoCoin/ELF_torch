from collections import Counter
from typing import Dict, Iterable, List, Optional

import torch


def unigram_entropy(texts: Iterable[str]) -> float:
    counts = Counter()
    total = 0
    for text in texts:
        tokens = text.split()
        counts.update(tokens)
        total += len(tokens)
    if total == 0:
        return 0.0
    probs = torch.tensor([count / total for count in counts.values()], dtype=torch.float64)
    return float(-(probs * probs.log()).sum().item())


@torch.no_grad()
def generative_perplexity(
    texts: List[str],
    *,
    model_name: str = "gpt2-large",
    batch_size: int = 4,
    max_length: int = 1024,
    device: Optional[str] = None,
) -> Optional[float]:
    nonempty = [text for text in texts if text.strip()]
    if not nonempty:
        return None
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        return None

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    for i in range(0, len(nonempty), batch_size):
        batch = nonempty[i : i + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        out = model(**enc, labels=labels)
        token_count = (labels != -100).sum().item()
        total_nll += out.loss.item() * token_count
        total_tokens += token_count
    if total_tokens == 0:
        return None
    return float(torch.exp(torch.tensor(total_nll / total_tokens)).item())


def bleu_score(predictions: List[str], references: List[str]) -> Optional[float]:
    try:
        import sacrebleu
    except ImportError:
        return None
    return float(sacrebleu.corpus_bleu(predictions, [references]).score)


def rouge_scores(predictions: List[str], references: List[str]) -> Dict[str, Optional[float]]:
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return {"rouge1": None, "rouge2": None, "rougeL": None}
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    n = max(1, len(predictions))
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        for key in totals:
            totals[key] += scores[key].fmeasure
    return {key: value / n * 100.0 for key, value in totals.items()}
