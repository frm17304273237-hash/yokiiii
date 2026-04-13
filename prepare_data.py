import os
import random
import re
from datasets import load_dataset


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def is_bad_text(text: str) -> bool:
    if len(text) < 2:
        return True
    bad_patterns = ["+---", "|", "_bar_", "http://", "https://"]
    if any(p in text for p in bad_patterns):
        return True
    return False


def clean_pair(src: str, tgt: str, max_len: int = 80):
    src = normalize_text(src)
    tgt = normalize_text(tgt)

    if is_bad_text(src) or is_bad_text(tgt):
        return None

    src_tokens = src.split()
    tgt_tokens = tgt.split()

    if len(src_tokens) < 3 or len(tgt_tokens) < 3:
        return None

    if len(src_tokens) > max_len or len(tgt_tokens) > max_len:
        return None

    ratio = max(len(src_tokens), len(tgt_tokens)) / max(1, min(len(src_tokens), len(tgt_tokens)))
    if ratio > 3.0:
        return None

    return src, tgt


def write_pairs(path, pairs):
    with open(path, "w", encoding="utf-8") as f:
        for src, tgt in pairs:
            f.write(f"{src}\t{tgt}\n")


def build_from_opus_books(
    output_dir="data",
    src_lang="de",
    tgt_lang="en",
    max_samples=50000,
    seed=42,
    max_len=80,
):
    ensure_dir(output_dir)
    random.seed(seed)

    dataset = load_dataset("Helsinki-NLP/opus_books", f"{src_lang}-{tgt_lang}")

    all_pairs = []
    seen = set()

    for item in dataset["train"]:
        trans = item["translation"]
        src = trans[src_lang]
        tgt = trans[tgt_lang]

        cleaned = clean_pair(src, tgt, max_len=max_len)
        if cleaned is None:
            continue

        if cleaned in seen:
            continue
        seen.add(cleaned)
        all_pairs.append(cleaned)

    random.shuffle(all_pairs)
    all_pairs = all_pairs[:max_samples]

    n = len(all_pairs)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)

    train_pairs = all_pairs[:n_train]
    val_pairs = all_pairs[n_train:n_train + n_val]
    test_pairs = all_pairs[n_train + n_val:]

    write_pairs(os.path.join(output_dir, "train.txt"), train_pairs)
    write_pairs(os.path.join(output_dir, "val.txt"), val_pairs)
    write_pairs(os.path.join(output_dir, "test.txt"), test_pairs)

    print(f"Done. train={len(train_pairs)}, val={len(val_pairs)}, test={len(test_pairs)}")


if __name__ == "__main__":
    build_from_opus_books(
        output_dir="data",
        src_lang="de",
        tgt_lang="en",
        max_samples=50000,
        seed=42,
        max_len=80,
    )