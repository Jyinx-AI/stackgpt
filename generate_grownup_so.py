"""Generate from the grown-up SO model, with temperature sampling.
Usage: .venv/bin/python generate_grownup_so.py "prompt" [max_tokens] [temperature]
Lower temperature = more confident / less random, usually more coherent.
Loads tiny_so_gpt_grownup.pt — no retraining.
"""
import sys, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F
from tiny_so_gpt import TinyGPT, encode, decode, stoi, BLOCK_SIZE

prompt = sys.argv[1] if len(sys.argv) > 1 else "import pygame"
max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 200
temp = float(sys.argv[3]) if len(sys.argv) > 3 else 0.7

prompt = "".join(c for c in prompt if c in stoi)
if not prompt:
    prompt = "def"

model = TinyGPT()
model.load_state_dict(torch.load("tiny_so_gpt_grownup.pt", map_location="cpu"))
model.eval()
idx = torch.tensor([encode(prompt)], dtype=torch.long)
with torch.no_grad():
    for _ in range(max_tokens):
        idx_cond = idx[:, -BLOCK_SIZE:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temp
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)
print(decode(idx[0].tolist()))
