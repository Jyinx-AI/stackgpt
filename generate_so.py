"""Generate text from the Stack Overflow tiny GPT.
Usage: .venv/bin/python generate_so.py "Your prompt here" [max_tokens]
Loads tiny_so_gpt.pt — no retraining.
"""
import sys, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import torch
from tiny_so_gpt import TinyGPT, encode, decode, stoi

prompt = sys.argv[1] if len(sys.argv) > 1 else "def "
max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 200

prompt = "".join(c for c in prompt if c in stoi)
if not prompt:
    prompt = "def"

model = TinyGPT()
model.load_state_dict(torch.load("tiny_so_gpt.pt", map_location="cpu"))
model.eval()
with torch.no_grad():
    ctx = torch.tensor([encode(prompt)], dtype=torch.long)
    out = model.generate(ctx, max_new_tokens=max_tokens)[0].tolist()
print(decode(out))
