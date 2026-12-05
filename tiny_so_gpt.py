"""Tiny GPT, built from scratch in PyTorch — char-level, like nanoGPT.
Made for Joel by Lux. Run: .venv/bin/python tiny_gpt.py
Trains on input.txt (Tiny Shakespeare) for a few hundred steps on CPU,
then generates text. No GPU here, so it's CPU-only — intentionally tiny.
"""
import math, os, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- config: intentionally tiny so it trains in ~1 min on CPU ---
BLOCK_SIZE = 64      # context length
BATCH_SIZE = 32
N_EMBD = 64
N_HEAD = 4
N_LAYER = 2
DROPOUT = 0.0
LR = 3e-3
MAX_ITERS = 800
EVAL_EVERY = 50
SEED = 1337
DEVICE = "cpu"

torch.manual_seed(SEED)
random.seed(SEED)
torch.set_num_threads(4)

# --- data ---
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join(itos[i] for i in l)
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
print(f"dataset: {len(text):,} chars, vocab={vocab_size}, train={len(train_data):,} val={len(val_data):,}")

def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([d[i:i+BLOCK_SIZE] for i in ix])
    y = torch.stack([d[i+1:i+BLOCK_SIZE+1] for i in ix])
    return x, y

@torch.no_grad()
def estimate_loss(model):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(20)
        for k in range(20):
            x, y = get_batch(split)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

# --- the GPT ---
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(N_EMBD, head_size, bias=False)
        self.query = nn.Linear(N_EMBD, head_size, bias=False)
        self.value = nn.Linear(N_EMBD, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))
        self.dropout = nn.Dropout(DROPOUT)
    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x); q = self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        return wei @ v

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_EMBD, 4 * N_EMBD), nn.ReLU(),
            nn.Linear(4 * N_EMBD, N_EMBD), nn.Dropout(DROPOUT))
    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa = MultiHeadAttention(N_HEAD, N_EMBD // N_HEAD)
        self.ffwd = FeedForward()
        self.ln1 = nn.LayerNorm(N_EMBD)
        self.ln2 = nn.LayerNorm(N_EMBD)
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, N_EMBD)
        self.position_embedding = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = nn.Sequential(*[Block() for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size)
    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.token_embedding(idx)
        pos = self.position_embedding(torch.arange(T, device=idx.device))
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B*T, -1), targets.view(B*T))
        return logits, loss
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -BLOCK_SIZE:]
            logits, _ = self(idx_cond)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

if __name__ == "__main__":
    model = TinyGPT()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params:,} parameters, {N_LAYER} layers, {N_HEAD} heads, embd={N_EMBD}")
    print(f"torch {torch.__version__}, cuda={torch.cuda.is_available()} (no GPU in this VM, CPU only)")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    t0 = time.time()
    for it in range(MAX_ITERS):
        if it % EVAL_EVERY == 0 or it == MAX_ITERS - 1:
            losses = estimate_loss(model)
            print(f"step {it:4d}  train loss {losses['train']:.4f}  val loss {losses['val']:.4f}  ({time.time()-t0:.0f}s)")
        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    print(f"done in {time.time()-t0:.0f}s")
    torch.save(model.state_dict(), "tiny_so_gpt.pt")
    # save vocab for later use
    import json
    with open("vocab.json", "w") as f:
        json.dump({"chars": chars, "block_size": BLOCK_SIZE, "n_embd": N_EMBD, "n_head": N_HEAD, "n_layer": N_LAYER}, f)
    print("\n--- generated samples ---")
    for prompt in ["To be, or not", "ROMEO:", "The king"]:
        ctx = torch.tensor([encode(prompt)], dtype=torch.long)
        out = model.generate(ctx, max_new_tokens=200)[0].tolist()
        print(f"\n[{prompt!r}]\n{decode(out)}")
        print("-" * 60)
