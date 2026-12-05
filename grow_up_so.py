"""Grow up the Stack Overflow model: continue training from tiny_so_gpt.pt
for 3000 more steps (3800 total), LR 1e-3, same architecture.
Same recipe as the Shakespeare grown-up clone, which dropped loss
2.11 -> 1.71 and killed the 'food spontire' loop.
"""
import time, torch
from tiny_so_gpt import TinyGPT, encode, decode, get_batch, estimate_loss

MAX_ITERS = 3000
LR = 1e-3
EVAL_EVERY = 250

model = TinyGPT()
model.load_state_dict(torch.load("tiny_so_gpt.pt", map_location="cpu"))
model.train()
print("starting from SO checkpoint, loss was ~2.02 train / 1.90 val", flush=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
t0 = time.time()
for it in range(MAX_ITERS):
    if it % EVAL_EVERY == 0 or it == MAX_ITERS - 1:
        losses = estimate_loss(model)
        print(f"step {it:4d}  train loss {losses['train']:.4f}  val loss {losses['val']:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
print(f"done in {time.time()-t0:.0f}s")
torch.save(model.state_dict(), "tiny_so_gpt_grownup.pt")
print("\n--- grown-up samples ---")
for prompt in ["import pygame", "def hello():", "Q: How do I sort a list in Python?"]:
    ctx = torch.tensor([encode(prompt)], dtype=torch.long)
    with torch.no_grad():
        out = model.generate(ctx, max_new_tokens=200)[0].tolist()
    print(f"\n[{prompt!r}]\n{decode(out)}")
    print("-" * 60)
