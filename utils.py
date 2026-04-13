import math
import os
import random
from collections import Counter

import numpy as np
import torch


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def generate_square_subsequent_mask(sz, device):
    mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1).bool()
    return mask


def create_pad_mask(seq, pad_idx):
    return (seq == pad_idx)


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_val_loss, src_vocab, tgt_vocab, config_dict):
    ckpt = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "src_vocab": src_vocab.state_dict(),
        "tgt_vocab": tgt_vocab.state_dict(),
        "config": config_dict,
    }
    torch.save(ckpt, path)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _get_ngrams(tokens, n):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def sentence_bleu(reference: str, prediction: str, max_n: int = 4) -> float:
    ref_tokens = reference.strip().split()
    pred_tokens = prediction.strip().split()

    if len(pred_tokens) == 0:
        return 0.0

    precisions = []
    for n in range(1, max_n + 1):
        pred_ngrams = _get_ngrams(pred_tokens, n)
        ref_ngrams = _get_ngrams(ref_tokens, n)

        if len(pred_ngrams) == 0:
            precisions.append(1e-9)
            continue

        pred_counter = Counter(pred_ngrams)
        ref_counter = Counter(ref_ngrams)

        overlap = 0
        for gram, cnt in pred_counter.items():
            overlap += min(cnt, ref_counter.get(gram, 0))

        precisions.append(max(overlap / len(pred_ngrams), 1e-9))

    # brevity penalty
    ref_len = len(ref_tokens)
    pred_len = len(pred_tokens)
    if pred_len > ref_len:
        bp = 1.0
    else:
        bp = math.exp(1 - ref_len / max(pred_len, 1))

    score = bp * math.exp(sum(math.log(p) for p in precisions) / max_n)
    return float(score)