"""Tokenize the mix into flat binary files (Plan v1, Chapter 1, step 5).

Every document becomes its token IDs followed by <|endoftext|> (ID 0). All documents are
concatenated into one long array of uint16 and written to disk:

  train.bin, val.bin   raw uint16 token IDs; the training loop memory-maps these and reads
                       random 512-token windows, so the dataset never has to fit in RAM
  meta.json            vocab size, end token ID, dtype, token counts

Usage:
  python tokenize_data.py --tokenizer data/tokenizer.json \
      --train data/train_mix.txt --val data/val_mix.txt --out-dir data/
  Smoke test: add --max-docs 20000 (tokenizes only the first N docs of each file)

Needs: pip install tokenizers numpy
"""

import argparse
import json
import os
import time

import numpy as np
from tokenizers import Tokenizer

SEP = "<|endoftext|>"
DTYPE = np.uint16  # IDs < 65,536 fit in 2 bytes; halves the file size vs int32


def iter_docs(path, chunk_size=1 << 24):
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
        for enc in tok.encode_batch(batch):  # parallel in Rust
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
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-docs", type=int, default=0, help="per file; 0 = all")
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    eot = tok.token_to_id(SEP)
    assert tok.get_vocab_size() <= np.iinfo(DTYPE).max + 1, "vocab too large for uint16"
    os.makedirs(args.out_dir, exist_ok=True)

    meta = {"vocab_size": tok.get_vocab_size(), "eot_id": eot, "dtype": "uint16"}
    for split, src in (("train", args.train), ("val", args.val)):
        dst = os.path.join(args.out_dir, f"{split}.bin")
        t0 = time.time()
        n_docs, n_tok = tokenize_file(tok, eot, src, dst, args.max_docs)
        data = verify(tok, eot, src, dst, n_tok)
        meta[f"{split}_tokens"] = n_tok
        meta[f"{split}_docs"] = n_docs
        print(f"{split:5}  {n_docs:>10,} docs  {n_tok:>12,} tokens  "
              f"{os.path.getsize(dst) / 1e6:8.1f} MB  {time.time() - t0:5.0f}s  verified")
        sample = data[:40].tolist()
        print(f"       first tokens: {tok.decode(sample, skip_special_tokens=False)!r}")

    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    steps = meta["train_tokens"] // (64 * 512)
    print(f"\nmeta.json written. One pass at batch 64 x 512 tokens = {steps:,} training steps.")


if __name__ == "__main__":
    main()