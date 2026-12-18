# utils.py
# Shared tools for the lesson.
# CharDataset chops the text into practice questions.
# TinyGPT is the model that tries to answer them.
# Both the trainer process and the save file use these tools.

import torch
from torch.utils.data import Dataset


class CharDataset(Dataset):
    """
    Character-level dataset for next-character prediction.
    Each sample: (input sequence of length seq_len, target character)
    """
    def __init__(self, text, seq_len=64, stoi=None, itos=None, chars=None):
        self.text = text
        self.seq_len = seq_len
        if stoi is not None:
            self.stoi = dict(stoi)
            self.itos = dict(itos) if itos is not None else {i: ch for ch, i in self.stoi.items()}
            self.chars = list(chars) if chars is not None else [self.itos[i] for i in sorted(self.itos)]
        else:
            self.chars = sorted(list(set(text)))
            self.stoi = {ch: i for i, ch in enumerate(self.chars)}
            self.itos = {i: ch for i, ch in enumerate(self.chars)}
        missing = set(text) - self.stoi.keys()
        if missing:
            raise ValueError(f"Text contains {len(missing)} character(s) missing from the vocabulary.")
        self.data = [self.stoi[c] for c in text]

    def __len__(self):
        return max(0, len(self.data) - self.seq_len)

    def __getitem__(self, idx):
        # x is the current window; y is the character right after it.
        x = torch.tensor(self.data[idx : idx + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.data[idx + self.seq_len], dtype=torch.long)
        return x, y


class TinyGPT(torch.nn.Module):
    """
    Character-level transformer, same weight layout as the Shakespeare trainer.
    Token embedding, position embedding, stacked encoder layers, then the head.
    Returns logits for the last position only.
    """
    def __init__(self, vocab_size, d_model=64, num_heads=4, num_layers=3,
                 max_seq=64, dropout=0.1, dim_feedforward=256):
        super().__init__()
        if num_heads < 1:
            raise ValueError("num_heads must be at least 1.")
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be between 0 and 1.")
        if dim_feedforward < 1:
            raise ValueError("dim_feedforward must be at least 1.")

        self.max_seq = max_seq
        self.token_emb = torch.nn.Embedding(vocab_size, d_model)
        self.pos_emb = torch.nn.Embedding(max_seq, d_model)
        self.blocks = torch.nn.ModuleList([
            torch.nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
            )
            for _ in range(num_layers)
        ])
        self.ln_f = torch.nn.LayerNorm(d_model)
        self.head = torch.nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        if idx.size(1) > self.max_seq:
            idx = idx[:, -self.max_seq:]
        length = idx.size(1)
        positions = torch.arange(length, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(positions)[None, :, :]
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        # Use the last position to guess the next character.
        return self.head(x)[:, -1, :]
