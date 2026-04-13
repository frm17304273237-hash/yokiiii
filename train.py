from functools import partial

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from vocab import Vocab
from dataset import read_parallel_file, tokenize, TranslationDataset, collate_fn
from model import Seq2SeqTransformer
from utils import (
    ensure_dir,
    generate_square_subsequent_mask,
    create_pad_mask,
    save_checkpoint,
)


def build_vocabs(train_pairs, min_freq=2):
    src_sentences = []
    tgt_sentences = []

    for src, tgt in train_pairs:
        src_tokens = ["<bos>"] + tokenize(src) + ["<eos>"]
        tgt_tokens = ["<bos>"] + tokenize(tgt) + ["<eos>"]
        src_sentences.append(src_tokens)
        tgt_sentences.append(tgt_tokens)

    src_vocab = Vocab(min_freq=min_freq)
    tgt_vocab = Vocab(min_freq=min_freq)
    src_vocab.build(src_sentences)
    tgt_vocab.build(tgt_sentences)
    return src_vocab, tgt_vocab


def run_epoch(model, dataloader, criterion, optimizer, device, pad_idx, train=True):
    model.train() if train else model.eval()
    total_loss = 0.0

    for batch in tqdm(dataloader, leave=False):
        src = batch["src"].to(device)
        tgt_input = batch["tgt_input"].to(device)
        tgt_output = batch["tgt_output"].to(device)

        tgt_mask = generate_square_subsequent_mask(tgt_input.size(1), device=device)
        src_key_padding_mask = create_pad_mask(src, pad_idx).to(device)
        tgt_key_padding_mask = create_pad_mask(tgt_input, pad_idx).to(device)

        if train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            logits = model(
                src=src,
                tgt_input=tgt_input,
                src_key_padding_mask=src_key_padding_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=src_key_padding_mask,
                tgt_mask=tgt_mask,
            )

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                tgt_output.reshape(-1),
            )

            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def main():
    cfg = Config()

    ensure_dir(cfg.checkpoint_dir)
    ensure_dir(cfg.output_dir)

    train_pairs = read_parallel_file(cfg.train_path)
    val_pairs = read_parallel_file(cfg.val_path)

    src_vocab, tgt_vocab = build_vocabs(train_pairs, cfg.min_freq)

    train_dataset = TranslationDataset(train_pairs, src_vocab, tgt_vocab, cfg.max_len)
    val_dataset = TranslationDataset(val_pairs, src_vocab, tgt_vocab, cfg.max_len)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=partial(
            collate_fn,
            src_pad_idx=src_vocab.stoi("<pad>"),
            tgt_pad_idx=tgt_vocab.stoi("<pad>")
        ),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=partial(
            collate_fn,
            src_pad_idx=src_vocab.stoi("<pad>"),
            tgt_pad_idx=tgt_vocab.stoi("<pad>")
        ),
    )

    model = Seq2SeqTransformer(
        len(src_vocab),
        len(tgt_vocab),
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_encoder_layers=cfg.num_encoder_layers,
        num_decoder_layers=cfg.num_decoder_layers,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
        pad_idx=src_vocab.stoi("<pad>")
    ).to(cfg.device)

    print("Device:", cfg.device)

    criterion = nn.CrossEntropyLoss(
        ignore_index=tgt_vocab.stoi("<pad>"),
        label_smoothing=cfg.label_smoothing
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay
    )

    best_val_loss = float("inf")

    for epoch in range(cfg.epochs):
        train_loss = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            cfg.device,
            src_vocab.stoi("<pad>"),
            True
        )
        val_loss = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer,
            cfg.device,
            src_vocab.stoi("<pad>"),
            False
        )

        print(f"Epoch {epoch + 1}: Train {train_loss:.4f} | Val {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                cfg.best_model_path,
                model,
                optimizer,
                None,
                epoch,
                best_val_loss,
                src_vocab,
                tgt_vocab,
                cfg.__dict__,
            )
            print("Saved best model!")


if __name__ == "__main__":
    main()