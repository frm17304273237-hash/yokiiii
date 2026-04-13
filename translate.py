from functools import partial

import torch
from torch.utils.data import DataLoader

from config import Config
from vocab import Vocab
from dataset import read_parallel_file, TranslationDataset, collate_fn
from model import Seq2SeqTransformer
from utils import ensure_dir, create_pad_mask, sentence_bleu


def has_repeat_ngram(tokens, next_token, n):
    if n <= 1:
        return False

    cand = tokens + [next_token]
    if len(cand) < n:
        return False

    new_ngram = tuple(cand[-n:])
    old = set(tuple(cand[i:i + n]) for i in range(len(cand) - n))
    return new_ngram in old


def beam_search_decode(model, src_tensor, src_vocab, tgt_vocab, cfg):
    model.eval()
    device = cfg.device

    bos_idx = tgt_vocab.stoi("<bos>")
    eos_idx = tgt_vocab.stoi("<eos>")
    pad_idx = tgt_vocab.stoi("<pad>")

    src_tensor = src_tensor.to(device)
    src_key_padding_mask = create_pad_mask(src_tensor, src_vocab.stoi("<pad>")).to(device)

    beams = [([bos_idx], 0.0)]
    finished = []

    for _ in range(cfg.max_decode_len):
        new_beams = []

        for seq, score in beams:
            if seq[-1] == eos_idx:
                finished.append((seq, score))
                continue

            ys = torch.tensor([seq], dtype=torch.long, device=device)
            tgt_key_padding_mask = create_pad_mask(ys, pad_idx).to(device)
            tgt_mask = torch.triu(
                torch.ones(ys.size(1), ys.size(1), device=device), diagonal=1
            ).bool()

            with torch.no_grad():
                logits = model(
                    src=src_tensor,
                    tgt_input=ys,
                    src_key_padding_mask=src_key_padding_mask,
                    tgt_key_padding_mask=tgt_key_padding_mask,
                    memory_key_padding_mask=src_key_padding_mask,
                    tgt_mask=tgt_mask,
                )

            log_probs = torch.log_softmax(logits[:, -1, :], dim=-1).squeeze(0)
            topk_log_probs, topk_ids = torch.topk(log_probs, cfg.beam_size * 2)

            for lp, idx in zip(topk_log_probs.tolist(), topk_ids.tolist()):
                if idx == pad_idx:
                    continue
                if has_repeat_ngram(seq[1:], idx, cfg.no_repeat_ngram_size):
                    continue
                new_seq = seq + [idx]
                new_score = score + lp
                new_beams.append((new_seq, new_score))

        if not new_beams:
            break

        def norm_score(item):
            seq, score = item
            length = max(1, len(seq) - 1)
            return score / (length ** cfg.length_penalty)

        new_beams = sorted(new_beams, key=norm_score, reverse=True)[:cfg.beam_size]
        beams = new_beams

    candidates = finished if finished else beams
    best_seq, _ = max(
        candidates,
        key=lambda item: item[1] / (max(1, len(item[0]) - 1) ** cfg.length_penalty)
    )

    result_ids = best_seq[1:]
    tokens = []
    for idx in result_ids:
        tok = tgt_vocab.itos(idx)
        if tok == "<eos>":
            break
        tokens.append(tok)
    return " ".join(tokens)


def main():
    cfg = Config()
    ensure_dir(cfg.output_dir)

    checkpoint = torch.load(cfg.best_model_path, map_location=cfg.device)

    src_vocab = Vocab.load_state_dict(checkpoint["src_vocab"])
    tgt_vocab = Vocab.load_state_dict(checkpoint["tgt_vocab"])

    model = Seq2SeqTransformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_encoder_layers=cfg.num_encoder_layers,
        num_decoder_layers=cfg.num_decoder_layers,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
        pad_idx=src_vocab.stoi("<pad>")
    ).to(cfg.device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_pairs = read_parallel_file(cfg.test_path)
    test_dataset = TranslationDataset(test_pairs, src_vocab, tgt_vocab, max_len=cfg.max_len)
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=partial(
            collate_fn,
            src_pad_idx=src_vocab.stoi("<pad>"),
            tgt_pad_idx=tgt_vocab.stoi("<pad>")
        )
    )

    scores = []
    lines = []

    for i, batch in enumerate(test_loader, start=1):
        src = batch["src"]
        src_text = batch["src_texts"][0]
        tgt_text = batch["tgt_texts"][0]

        pred = beam_search_decode(model, src, src_vocab, tgt_vocab, cfg)
        score = sentence_bleu(tgt_text, pred)
        scores.append(score)

        info = (
            f"[Sample {i}]\n"
            f"SRC : {src_text}\n"
            f"REF : {tgt_text}\n"
            f"PRED: {pred}\n"
            f"BLEU4: {score:.4f}\n"
        )
        print(info)
        lines.append(info)

    avg_score = sum(scores) / len(scores) if scores else 0.0
    summary = f"\nAverage sentence BLEU-4: {avg_score:.4f}\n"
    print(summary)
    lines.append(summary)

    with open(cfg.result_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Results saved to {cfg.result_path}")


if __name__ == "__main__":
    main()