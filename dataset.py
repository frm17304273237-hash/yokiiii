import torch
from torch.utils.data import Dataset


def tokenize(text):
    return text.strip().lower().split()


def read_parallel_file(path):
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            src, tgt = parts
            pairs.append((src, tgt))
    return pairs


class TranslationDataset(Dataset):
    def __init__(self, pairs, src_vocab, tgt_vocab, max_len=50):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src_text, tgt_text = self.pairs[idx]

        src_tokens = ["<bos>"] + tokenize(src_text)[: self.max_len - 2] + ["<eos>"]
        tgt_tokens = ["<bos>"] + tokenize(tgt_text)[: self.max_len - 2] + ["<eos>"]

        src_ids = self.src_vocab.encode(src_tokens)
        tgt_ids = self.tgt_vocab.encode(tgt_tokens)

        tgt_input = tgt_ids[:-1]
        tgt_output = tgt_ids[1:]

        return {
            "src_text": src_text,
            "tgt_text": tgt_text,
            "src_ids": src_ids,
            "tgt_input_ids": tgt_input,
            "tgt_output_ids": tgt_output,
        }


def pad_sequence(seqs, pad_value):
    max_len = max(len(x) for x in seqs)
    padded = []
    for seq in seqs:
        padded.append(seq + [pad_value] * (max_len - len(seq)))
    return torch.tensor(padded, dtype=torch.long)


def collate_fn(batch, src_pad_idx, tgt_pad_idx):
    src_ids = [item["src_ids"] for item in batch]
    tgt_input_ids = [item["tgt_input_ids"] for item in batch]
    tgt_output_ids = [item["tgt_output_ids"] for item in batch]

    src_batch = pad_sequence(src_ids, src_pad_idx)
    tgt_input_batch = pad_sequence(tgt_input_ids, tgt_pad_idx)
    tgt_output_batch = pad_sequence(tgt_output_ids, tgt_pad_idx)

    src_texts = [item["src_text"] for item in batch]
    tgt_texts = [item["tgt_text"] for item in batch]

    return {
        "src_texts": src_texts,
        "tgt_texts": tgt_texts,
        "src": src_batch,
        "tgt_input": tgt_input_batch,
        "tgt_output": tgt_output_batch,
    }