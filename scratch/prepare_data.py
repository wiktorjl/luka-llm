"""Build data/scratch/: everything the from-scratch trainer reads, in one folder.

  train.bin, val.bin     every document as token IDs + <|endoftext|> (ID 0), concatenated, uint16.
                         Training memory-maps these and reads random 512-token windows,
                         so the 1.1 GB dataset never has to fit in RAM.
  meta.json              vocab size, special token IDs, token counts
  tokenizer.json         the step 4 tokenizer (+ tokenizer_config.json, if the preamble made one)
  sft/*.jsonl            closed- and open-book prompt/completion pairs from build_sft_data.py

Reuses the preamble's outputs: data/train_mix.txt, data/val_mix.txt, data/tokenizer.json, data/sft/.

Usage:
  python scratch/prepare_data.py                      # reads data/, writes data/scratch/
  python scratch/prepare_data.py --max-docs 20000     # small version for a quick test
Needs: numpy, tokenizers
"""

import argparse
import glob
import json
import os
import shutil
import time

import numpy as np
from tokenizers import Tokenizer

SEP = "<|endoftext|>"
DTYPE = np.uint16  # IDs below 65,536 fit in 2 bytes: half the size of int32


def iter_docs(path, chunk_size=1 << 24):
    """Yield documents split on <|endoftext|> without loading the whole file."""
    buf = ""
    with open(path, encoding="utf-8") as f:
        while chunk := f.read(chunk_size):
            buf += chunk
            parts = buf.split(SEP)
            buf = parts.pop()
            yield from (p.strip() for p in parts if p.strip())
    if buf.strip():
        yield buf.strip()


def tokenize_file(tok, eot, src, dst, max_docs, batch_size=10_000):
    """Stream documents in, write tokens out. Memory stays flat regardless of file size."""
    n_docs = n_tok = 0
    batch = []

    def flush(out):
        nonlocal n_tok
        ids = []
        for enc in tok.encode_batch(batch):  # runs in parallel in Rust
            ids.extend(enc.ids)
            ids.append(eot)
        arr = np.array(ids, dtype=DTYPE)
        arr.tofile(out)
        n_tok += len(arr)
        batch.clear()

    with open(dst, "wb") as out:
        for doc in iter_docs(src):
            batch.append(doc)
            n_docs += 1
            if len(batch) == batch_size:
                flush(out)
            if max_docs and n_docs >= max_docs:
                break
        if batch:
            flush(out)
    return n_docs, n_tok


def verify(tok, eot, src, dst, n_tok):
    """Read the .bin back exactly as training will, and check it against the source text."""
    data = np.memmap(dst, dtype=DTYPE, mode="r")
    assert len(data) == n_tok, f"{dst}: expected {n_tok} tokens, file has {len(data)}"
    assert int(data.max()) < tok.get_vocab_size(), f"{dst}: token ID out of range"
    first_doc = next(iter_docs(src))
    end = int(np.argmax(data == eot))  # position of the first <|endoftext|>
    assert tok.decode(data[:end].tolist()) == first_doc, f"{dst}: first document does not round-trip"
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="folder with the preamble's outputs")
    ap.add_argument("--out", default="data/scratch")
    ap.add_argument("--max-docs", type=int, default=0, help="per split; 0 = all")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "sft"), exist_ok=True)

    tok_path = os.path.join(args.data, "tokenizer.json")
    tok = Tokenizer.from_file(tok_path)
    eot, pad = tok.token_to_id(SEP), tok.token_to_id("<|pad|>")
    assert tok.get_vocab_size() <= np.iinfo(DTYPE).max + 1, "vocabulary too large for uint16"

    meta = {"vocab_size": tok.get_vocab_size(), "eot_id": eot, "pad_id": pad, "dtype": "uint16"}
    for split in ("train", "val"):
        src, dst = os.path.join(args.data, f"{split}_mix.txt"), os.path.join(args.out, f"{split}.bin")
        t0 = time.time()
        n_docs, n_tok = tokenize_file(tok, eot, src, dst, args.max_docs)
        data = verify(tok, eot, src, dst, n_tok)
        meta[f"{split}_tokens"], meta[f"{split}_docs"] = n_tok, n_docs
        print(f"{split:5}  {n_docs:>10,} docs  {n_tok:>12,} tokens  "
              f"{os.path.getsize(dst) / 1e6:8.1f} MB  {time.time() - t0:5.0f}s  verified")
        print(f"       first tokens: {tok.decode(data[:30].tolist(), skip_special_tokens=False)!r}")
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # tokenizer + fine-tuning data, so this one folder is all train.py needs
    shutil.copy(tok_path, args.out)
    cfg = os.path.join(args.data, "hf", "tinyllm-tokenizer", "tokenizer_config.json")
    if os.path.exists(cfg):
        shutil.copy(cfg, args.out)
    sft = sorted(glob.glob(os.path.join(args.data, "sft", "*.jsonl")))
    for p in sft:
        shutil.copy(p, os.path.join(args.out, "sft"))
    print(f"copied tokenizer and {len(sft)} fine-tuning files -> {args.out}")
    steps = meta["train_tokens"] // (64 * 512)
    print(f"one pass at batch 64 x 512 tokens = {steps:,} training steps")


if __name__ == "__main__":
    main()
