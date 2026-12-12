"""A Transformer small enough to train on a laptop CPU in under a minute, with its attention weights on show.

The same network does three jobs, which is the point of the architecture:

- masked pre-training: hide 15% of the tokens of unlabelled text and learn to guess them (self-supervised learning,
  the way BERT is trained);
- next-token prediction with a mask that hides the future (the way a GPT-style language model is trained), which
  gives a perplexity;
- classification: put a small layer on top of the pooled output and fine-tune everything on a few labelled texts.

Attention is written out instead of calling the library layer, so that `model.attention` holds, after any forward
pass, how much each token looked at each other token in each head.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from torch import nn

SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[MASK]", "[EOS]"]
PAD, UNK, CLS, MASK, EOS = range(5)


def train_bpe(texts: list[str], vocab_size: int = 3000) -> Tokenizer:
    """Learn a sub-word vocabulary by byte-pair encoding: start from characters, keep merging the most frequent pair."""
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL, show_progress=False))
    return tok


def encode(tok: Tokenizer, texts: list[str], max_len: int = 48, start: bool = True, end: bool = False) -> np.ndarray:
    """Texts to a padded matrix of token ids. `start` puts [CLS] first; `end` closes each text with [EOS]."""
    out = np.full((len(texts), max_len), PAD, dtype=np.int64)
    for k, enc in enumerate(tok.encode_batch(list(texts))):
        ids = ([CLS] if start else []) + enc.ids[: max_len - start - end] + ([EOS] if end else [])
        out[k, : len(ids)] = ids
    return out


class SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads, self.qkv, self.out = heads, nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.weights = None  # filled on every forward pass: batch x heads x tokens x tokens

    def forward(self, x: torch.Tensor, pad: torch.Tensor, causal: bool) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = (z.view(b, t, self.heads, d // self.heads).transpose(1, 2) for z in self.qkv(x).chunk(3, dim=-1))
        scores = q @ k.transpose(-2, -1) / math.sqrt(d // self.heads)  # how well each token's question matches each token's key
        scores = scores.masked_fill(pad[:, None, None, :], float("-inf"))  # nobody looks at padding
        if causal:
            scores = scores.masked_fill(torch.triu(torch.ones(t, t, dtype=torch.bool), 1), float("-inf"))  # nor at the future
        self.weights = scores.softmax(dim=-1)
        return self.out((self.weights @ v).transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.norm1, self.attention, self.norm2 = nn.LayerNorm(dim), SelfAttention(dim, heads), nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad, causal):
        x = x + self.drop(self.attention(self.norm1(x), pad, causal))
        return x + self.drop(self.mlp(self.norm2(x)))


class TinyTransformer(nn.Module):
    def __init__(self, vocab: int, dim: int = 96, heads: int = 4, layers: int = 2, max_len: int = 48, outputs: int = 0, dropout: float = 0.1, causal: bool = False, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.causal = causal
        self.tokens, self.positions = nn.Embedding(vocab, dim, padding_idx=PAD), nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList(Block(dim, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.bias = nn.Parameter(torch.zeros(vocab))  # the word-guessing head reuses the embedding table
        self.head = nn.Linear(dim, outputs) if outputs else None
        for table in (self.tokens, self.positions):  # small starting values, so that the first guesses are close to "any word is equally likely"
            nn.init.normal_(table.weight, std=0.02)

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        pad = ids == PAD
        x = self.tokens(ids) + self.positions(torch.arange(ids.shape[1]))[None]
        for block in self.blocks:
            x = block(x, pad, self.causal)
        return self.norm(x)

    def word_logits(self, ids: torch.Tensor) -> torch.Tensor:
        return self.hidden(ids) @ self.tokens.weight.T + self.bias

    def pooled(self, ids: torch.Tensor) -> torch.Tensor:
        h, keep = self.hidden(ids), (ids != PAD).float()[..., None]
        return (h * keep).sum(1) / keep.sum(1)  # the mean of the token vectors: one vector per text

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.pooled(ids))

    @property
    def attention(self) -> list[np.ndarray]:
        return [b.attention.weights.detach().numpy() for b in self.blocks]

    @property
    def size(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _batches(n: int, batch: int, steps: int, rng: np.random.Generator):
    for _ in range(steps):
        yield rng.integers(0, n, size=batch)


def pretrain_masked(model: TinyTransformer, ids: np.ndarray, steps: int = 600, batch: int = 128, lr: float = 3e-3, rate: float = 0.15, seed: int = 0) -> list[float]:
    """Self-supervised pre-training: mask 15% of the tokens, ask the network for the originals. No label is needed."""
    rng, opt, data = np.random.default_rng(seed), torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01), torch.from_numpy(ids)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    torch.manual_seed(seed)
    model.train()
    losses = []
    for pick in _batches(len(ids), batch, steps, rng):
        x = data[pick].clone()
        hide = (torch.from_numpy(rng.random(x.shape)) < rate) & (x > EOS)
        target = torch.where(hide, x, torch.full_like(x, -100))
        x[hide] = MASK
        guesses = model.hidden(x)[hide] @ model.tokens.weight.T + model.bias  # only the hidden positions are scored
        loss = nn.functional.cross_entropy(guesses, target[hide])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
    return losses


def train_next_token(model: TinyTransformer, ids: np.ndarray, steps: int = 600, batch: int = 128, lr: float = 3e-3, seed: int = 0) -> list[float]:
    """Language-model training: at every position, predict the token that comes next. The model must be built with causal=True."""
    assert model.causal
    rng, opt, data = np.random.default_rng(seed), torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01), torch.from_numpy(ids)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    torch.manual_seed(seed)
    model.train()
    losses = []
    for pick in _batches(len(ids), batch, steps, rng):
        x = data[pick]
        loss = nn.functional.cross_entropy(model.word_logits(x[:, :-1]).reshape(-1, model.bias.shape[0]), x[:, 1:].reshape(-1), ignore_index=PAD)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
    return losses


@torch.no_grad()
def token_nll(model: TinyTransformer, ids: np.ndarray, batch: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Per text: the sum of negative log-likelihoods of its tokens under a causal model, and how many tokens were scored."""
    model.eval()
    total, count = [], []
    for k in range(0, len(ids), batch):
        x = torch.from_numpy(ids[k : k + batch])
        nll = nn.functional.cross_entropy(model.word_logits(x[:, :-1]).transpose(1, 2), x[:, 1:], ignore_index=PAD, reduction="none")
        total.append(nll.sum(1).numpy())
        count.append((x[:, 1:] != PAD).sum(1).numpy())
    return np.concatenate(total), np.concatenate(count)


def fine_tune(model: TinyTransformer, ids: np.ndarray, y: np.ndarray, epochs: int = 6, batch: int = 32, lr: float = 1e-3, multi_label: bool = False, weights: np.ndarray | None = None, seed: int = 0) -> list[float]:
    """Supervised training of the whole network on labelled texts. y: class numbers, or a 0/1 matrix when multi_label."""
    rng, opt = np.random.default_rng(seed), torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    x_all, y_all = torch.from_numpy(ids), torch.from_numpy(np.asarray(y, dtype=np.float32 if multi_label else np.int64))
    w = None if weights is None else torch.tensor(weights, dtype=torch.float32)
    steps = epochs * math.ceil(len(ids) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    torch.manual_seed(seed)
    model.train()
    losses = []
    for _ in range(epochs):
        order = rng.permutation(len(ids))
        for k in range(0, len(ids), batch):
            pick = order[k : k + batch]
            out = model(x_all[pick])
            loss = nn.functional.binary_cross_entropy_with_logits(out, y_all[pick], pos_weight=w) if multi_label else nn.functional.cross_entropy(out, y_all[pick], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
    return losses


@torch.no_grad()
def scores(model: TinyTransformer, ids: np.ndarray, batch: int = 512, multi_label: bool = False) -> np.ndarray:
    """Probabilities per class (rows sum to one) or per label (each on its own, when multi_label)."""
    model.eval()
    out = torch.cat([model(torch.from_numpy(ids[k : k + batch])) for k in range(0, len(ids), batch)])
    return (out.sigmoid() if multi_label else out.softmax(dim=1)).numpy()


@torch.no_grad()
def embed(model: TinyTransformer, ids: np.ndarray, batch: int = 512) -> np.ndarray:
    """One vector per text: the pooled output, before any classification layer."""
    model.eval()
    return torch.cat([model.pooled(torch.from_numpy(ids[k : k + batch])) for k in range(0, len(ids), batch)]).numpy()


@torch.no_grad()
def masked_accuracy(model: TinyTransformer, ids: np.ndarray, rate: float = 0.15, seed: int = 0, batch: int = 512) -> tuple[float, float]:
    """Share of hidden tokens the network guesses exactly on texts it has not seen, and the share that always answering the commonest token would get."""
    rng, data = np.random.default_rng(seed), torch.from_numpy(ids)
    model.eval()
    hits, total, seen = 0, 0, []
    for k in range(0, len(ids), batch):
        x = data[k : k + batch].clone()
        hide = (torch.from_numpy(rng.random(x.shape)) < rate) & (x > EOS)
        truth = x[hide]
        x[hide] = MASK
        guess = (model.hidden(x)[hide] @ model.tokens.weight.T + model.bias).argmax(1)
        hits, total = hits + int((guess == truth).sum()), total + int(hide.sum())
        seen.append(truth.numpy())
    seen = np.concatenate(seen)
    return hits / max(1, total), float(np.bincount(seen).max() / max(1, len(seen)))
