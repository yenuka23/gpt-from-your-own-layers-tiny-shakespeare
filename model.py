"""
GPT From Your Own Layers: Tiny Shakespeare

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_data
import os
import tempfile
import urllib.request
import torch

def load_data(train_frac=0.9):
    filepath = os.path.join(tempfile.gettempdir(), "tinyshakespeare.txt")
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

    if not os.path.exists(filepath):
        urllib.request.urlretrieve(url, filepath)

    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    chars = sorted(list(set(text)))

    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    def encode(s):
        return [stoi[ch] for ch in s]

    def decode(ids):
        return "".join([itos[i] for i in ids])

    data = torch.tensor(encode(text), dtype=torch.long)

    n = int(train_frac * len(data))
    train_data = data[:n]
    val_data = data[n:]

    return chars, encode, decode, train_data, val_data

# Step 2 - get_batch
import torch

def get_batch(data, block_size, batch_size, generator=None):
    ix = torch.randint(len(data) - block_size, (batch_size,), generator=generator)

    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])

    return x, y

# Step 3 - BigramLanguageModel
import torch.nn as nn
import torch.nn.functional as F

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # Each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        """Return (logits of shape (B, T, vocab_size), loss or None)."""
        # idx and targets are both (B, T) tensor of integers
        logits = self.token_embedding_table(idx)  # (B, T, C) where C = vocab_size

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

# Step 4 - generate
import torch
import torch.nn.functional as F


@torch.no_grad()
def generate(model, idx, max_new_tokens, block_size, generator=None):
  for _ in range(max_new_tokens):
    # Crop context to the last block_size tokens
    idx_cond = idx[:, -block_size:]

    # Forward pass; ignore loss
    logits, _ = model(idx_cond)

    # Focus only on the last time step: (B, C)
    logits = logits[:, -1, :]

    # Convert logits to probabilities
    probs = F.softmax(logits, dim=-1)

    # Sample one token per row: (B, 1)
    idx_next = torch.multinomial(probs, num_samples=1, generator=generator)

    # Append sampled index to the running sequence: (B, T + 1)
    idx = torch.cat((idx, idx_next), dim=1)

  return idx

# Step 5 - train
import torch

def train(model, data, block_size, batch_size, steps, lr=1e-3, generator=None):
    # 1. Create the optimizer once before the training loop
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []

    for _ in range(steps):
        # 2. Sample a batch of data
        xb, yb = get_batch(data, block_size, batch_size, generator)

        # 3. Forward pass: evaluate the loss
        logits, loss = model(xb, yb)

        # 4. Backward pass and parameter update
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # 5. Record the loss as a plain Python float
        losses.append(loss.item())

    return losses

# Step 6 - estimate_loss
import torch

@torch.no_grad()
def estimate_loss(model, splits, block_size, batch_size, eval_iters, generator=None):
    out = {}
    # 1. Switch to evaluation mode
    model.eval()

    # 2. Compute mean loss for each split in order
    for split_name, data in splits.items():
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(data, block_size, batch_size, generator)
            logits, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split_name] = losses.mean().item()

    # 3. Switch back to training mode before returning
    model.train()
    return out

# Step 7 - average_past (not yet solved)
# TODO: implement

# Step 8 - Head (not yet solved)
# TODO: implement

# Step 9 - MultiHeadAttention (not yet solved)
# TODO: implement

# Step 10 - FeedForward (not yet solved)
# TODO: implement

# Step 11 - LayerNorm (not yet solved)
# TODO: implement

# Step 12 - Block (not yet solved)
# TODO: implement

# Step 13 - GPTLanguageModel (not yet solved)
# TODO: implement

