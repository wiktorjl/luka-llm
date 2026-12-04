"""Generate text with YOUR model.py: no transformers involved.

Works with your own checkpoints and with any model in the same format, including the preamble's.

Usage:
  python scratch/sample.py --model out-scratch/base --prompt "Once upon a time"
  python scratch/sample.py --model out-scratch/base --prompt "Once upon a time" --temperature 0.8 --n 3
  python scratch/sample.py --model xseedo/tinyllm-base --prompt "Once upon a time" --check-hf
      runs the preamble's trained weights through your code, then through Hugging Face's
      implementation, and checks the two produce the same tokens
"""

import argparse
import os

import torch
from tokenizers import Tokenizer

from model import load_hf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="folder (out-scratch/base) or Hub id (NAME/tinyllm-base)")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--tokens", type=int, default=80, help="max new tokens")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (always the most likely token)")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--n", type=int, default=1, help="samples to draw (useful with --temperature > 0)")
    ap.add_argument("--check-hf", action="store_true", help="compare greedy output with transformers")
    args = ap.parse_args()

    model, path = load_hf(args.model)
    tok = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
    ids = torch.tensor([tok.encode(args.prompt).ids])
    for i in range(args.n):
        torch.manual_seed(i)
        out = model.generate(ids, args.tokens, temperature=args.temperature, top_k=args.top_k,
                             stop_id=model.cfg.eos_id)
        new = out[0, ids.shape[1]:].tolist()
        print(f"{args.prompt}{tok.decode(new)}")

    if args.check_hf:
        from transformers import AutoModelForCausalLM
        hf = AutoModelForCausalLM.from_pretrained(path).eval()
        with torch.no_grad():
            ref = hf.generate(ids, max_new_tokens=args.tokens, do_sample=False,
                              eos_token_id=model.cfg.eos_id, pad_token_id=model.cfg.pad_id)
        mine = model.generate(ids, args.tokens, temperature=0.0, stop_id=model.cfg.eos_id)
        same = ref[0].tolist() == mine[0].tolist()
        print(f"\nHugging Face: {tok.decode(ref[0, ids.shape[1]:].tolist())}")
        print("identical tokens: YES, your model.py matches transformers" if same
              else "identical tokens: NO, the two implementations differ")


if __name__ == "__main__":
    main()
