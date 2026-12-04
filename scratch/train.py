"""The training loop, written from scratch. One script, three stages:

  pretrain  random weights + data/scratch/train.bin  -> out-scratch/base
  closed    out-scratch/base + sft/closed_*.jsonl    -> out-scratch/closed   (answer from memory)
  open      out-scratch/base + sft/open_*.jsonl      -> out-scratch/open     (answer from a fact card)

Hyperparameters match the preamble (AdamW, lr 1e-3 cosine with 300 warmup steps for pretraining,
1e-4 constant for fine-tuning, gradient clipping at 1.0), so results compare directly.

Usage:
  python scratch/train.py --stage pretrain --smoke     # 30 steps on a tiny slice: tests the plumbing
  python scratch/train.py --stage pretrain             # one full pass
  python scratch/train.py --stage closed               # needs out-scratch/base
"""

import argparse
import contextlib
import json
import math
import os
import random
import shutil
import sys
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from model import Config, TinyLLM, load_hf, save_hf

EARLY_CHECKPOINTS = {50, 100, 200, 500}  # most visible learning happens early: keep snapshots of it


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


# ------------------------------------------------------------------------------------- pretraining data

def get_batch(data, batch_size, seq_len, gen):
    """B random windows from the token stream. y is x shifted left by one: at every position the
    target is simply the token that came next in the text."""
    ix = torch.randint(len(data) - seq_len - 1, (batch_size,), generator=gen).tolist()
    x = torch.stack([torch.from_numpy(data[i: i + seq_len].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1: i + 1 + seq_len].astype(np.int64)) for i in ix])
    return x, y


def eval_windows(data, seq_len, n_windows):
    """The same fixed windows every time, so validation loss is comparable across steps and runs."""
    n = min(n_windows, (len(data) - 1) // seq_len)
    x = np.stack([data[i * seq_len: (i + 1) * seq_len] for i in range(n)]).astype(np.int64)
    y = np.stack([data[i * seq_len + 1: (i + 1) * seq_len + 1] for i in range(n)]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


# ------------------------------------------------------------------------------------- fine-tuning data

def encode_example(tok, row, eos_id, max_len):
    """prompt + completion + <|endoftext|> as one sequence. The prompt's targets are -100 (not graded):
    the model learns to produce the answer, not to predict the question."""
    p = tok.encode(row["prompt"]).ids
    c = tok.encode(row["completion"]).ids + [eos_id]
    ids, labels = (p + c)[: max_len + 1], ([-100] * len(p) + c)[: max_len + 1]
    return ids[:-1], labels[1:]  # input, target shifted by one (same rule as pretraining)


def collate(examples, pad_id):
    """Pad a batch to its longest example. Padding goes at the end and is never graded; with causal
    attention, real tokens can't see padding that comes after them, so no attention mask is needed."""
    T = max(len(x) for x, _ in examples)
    X = torch.full((len(examples), T), pad_id, dtype=torch.long)
    Y = torch.full((len(examples), T), -100, dtype=torch.long)
    for i, (x, y) in enumerate(examples):
        X[i, : len(x)], Y[i, : len(y)] = torch.tensor(x), torch.tensor(y)
    return X, Y


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# ------------------------------------------------------------------------------------- schedule + helpers

def lr_at(step, total, base_lr, warmup, cosine):
    """Linear warmup, then cosine decay to zero (pretraining) or flat (fine-tuning)."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    if not cosine:
        return base_lr
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate(model, batches, device, autocast):
    model.eval()
    total, count = 0.0, 0
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        with autocast():
            _, loss = model(x, y)
        n = (y != -100).sum().item()
        total, count = total + loss.item() * n, count + n
    model.train()
    return total / max(1, count)


def save_checkpoint(model, out_dir, data_dir):
    """Write to a temporary folder, then rename: a half-written checkpoint never appears (job.py
    uploads checkpoints while training continues)."""
    parent, leaf = os.path.split(out_dir)
    tmp = os.path.join(parent, "tmp-" + leaf)
    save_hf(model, tmp, data_dir)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.rename(tmp, out_dir)


def log(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


# ------------------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pretrain", "closed", "open"], required=True)
    ap.add_argument("--data", default="data/scratch", help="folder made by prepare_data.py")
    ap.add_argument("--out", default="out-scratch")
    ap.add_argument("--base", help="pretrained model for fine-tuning (default: OUT/base)")
    ap.add_argument("--smoke", action="store_true", help="tiny slice and 30 steps: tests the plumbing")
    ap.add_argument("--batch", type=int, help="sequences per step (default 64 pretrain, 32 fine-tune)")
    ap.add_argument("--grad-accum", type=int, default=1, help="micro-batches per update (16 GB Mac: --batch 16 --grad-accum 4)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (0 = full run)")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                    help="torch.compile for speed (default: on for pretraining on Linux + CUDA)")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = pick_device()
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def autocast():  # bf16 math on NVIDIA GPUs; full fp32 elsewhere (Mac, CPU)
        return torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    name = {"pretrain": "base", "closed": "closed", "open": "open"}[args.stage]
    out_dir = os.path.join(args.out, name)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "log.jsonl")
    if os.path.exists(log_path):
        os.remove(log_path)
    gen = torch.Generator().manual_seed(args.seed)

    with open(os.path.join(args.data, "meta.json")) as f:
        meta = json.load(f)

    if args.stage == "pretrain":
        model = TinyLLM(Config(vocab_size=meta["vocab_size"], eos_id=meta["eot_id"], pad_id=meta["pad_id"]))
        T = model.cfg.max_seq_len
        train = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")
        val = np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint16, mode="r")
        B = args.batch or 64
        total = args.max_steps or len(train) // (B * T * args.grad_accum)
        base_lr, warmup, cosine, eval_every = 1e-3, 300, True, 1000
        n_eval = 2048  # 2,048 windows x 512 = ~1M validation tokens
        if args.smoke:
            B, total, eval_every, n_eval = min(B, 8), args.max_steps or 30, 10, 32
            warmup = min(warmup, total // 3)
        ex, ey = eval_windows(val, T, n_eval)
        eval_batches = [(ex[i: i + B], ey[i: i + B]) for i in range(0, len(ex), B)]

        def next_batch():
            return get_batch(train, B, T, gen)
    else:
        base = args.base or os.path.join(args.out, "base")
        model, _ = load_hf(base)
        T = model.cfg.max_seq_len
        tok = Tokenizer.from_file(os.path.join(args.data, "tokenizer.json"))
        enc = lambda rows: [encode_example(tok, r, model.cfg.eos_id, T) for r in rows]
        train_rows = enc(read_jsonl(os.path.join(args.data, "sft", f"{args.stage}_train.jsonl")))
        test_rows = enc(read_jsonl(os.path.join(args.data, "sft", f"{args.stage}_test.jsonl")))
        B = args.batch or 32
        epochs = 4
        if args.smoke:
            B, test_rows = min(B, 8), test_rows[:64]
        per_epoch = math.ceil(len(train_rows) / (B * args.grad_accum))
        total = args.max_steps or (30 if args.smoke else per_epoch * epochs)
        base_lr, warmup, cosine, eval_every = 1e-4, 0, False, 10 if args.smoke else 50
        eval_batches = [collate(test_rows[i: i + B], model.cfg.pad_id) for i in range(0, len(test_rows), B)]
        order = []

        def next_batch():  # shuffle every epoch, like a deck of cards
            nonlocal order
            if len(order) < B:
                order = list(range(len(train_rows)))
                random.shuffle(order)
            pick, order = order[:B], order[B:]
            return collate([train_rows[i] for i in pick], model.cfg.pad_id)

    model.to(device).train()
    print(f"stage {args.stage} | device {device}{' bf16' if use_bf16 else ''} | {model.num_params() / 1e6:.1f}M params | "
          f"{total:,} steps x {B * args.grad_accum} sequences")

    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.999), eps=1e-8,
                            weight_decay=0.0, fused=device == "cuda")

    fwd = model
    want_compile = args.compile if args.compile is not None else (
        args.stage == "pretrain" and device == "cuda" and sys.platform == "linux")
    if want_compile:
        try:
            fwd = torch.compile(model)
            x, y = next_batch()
            with autocast():
                fwd(x.to(device), y.to(device))  # compile now, so a failure shows up before training
            print("torch.compile: on")
        except Exception as e:
            fwd = model
            print(f"torch.compile failed ({type(e).__name__}): continuing without it")

    t0 = last = time.time()
    tokens_since = 0
    for step in range(total):
        lr = lr_at(step, total, base_lr, warmup, cosine)
        for g in opt.param_groups:
            g["lr"] = lr

        # forward + backward, accumulated over micro-batches, then one update
        loss_sum = 0.0
        for _ in range(args.grad_accum):
            x, y = next_batch()
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with autocast():
                _, loss = fwd(x, y)
            (loss / args.grad_accum).backward()
            loss_sum += loss.item() / args.grad_accum
            tokens_since += x.numel()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        opt.zero_grad(set_to_none=True)

        done = step + 1
        if done % (5 if args.smoke else 50) == 0 or done == total:
            now = time.time()
            tps = tokens_since / (now - last)
            eta = (now - t0) / done * (total - done) / 60
            print(f"step {done:>6,}/{total:,} | loss {loss_sum:.3f} | lr {lr:.2e} | grad {grad_norm:.2f} | "
                  f"{tps / 1e3:,.0f}k tok/s | {eta:.1f} min left", flush=True)
            log(log_path, {"step": done, "loss": loss_sum, "lr": lr, "grad_norm": grad_norm, "tok_per_s": tps})
            last, tokens_since = now, 0
        if done % eval_every == 0 or done == total:
            v = evaluate(model, eval_batches, device, autocast)
            print(f"step {done:>6,} | val loss {v:.3f}", flush=True)
            log(log_path, {"step": done, "val_loss": v})
        if args.stage == "pretrain" and done != total and (done in EARLY_CHECKPOINTS or done % 1000 == 0):
            save_checkpoint(model, os.path.join(out_dir, f"checkpoint-{done}"), args.data)

    final = evaluate(model, eval_batches, device, autocast)
    save_hf(model, out_dir, args.data)
    minutes = (time.time() - t0) / 60
    log(log_path, {"final_val_loss": final, "minutes": minutes})
    print(f"final val loss {final:.3f} | {minutes:.1f} min | saved {out_dir}")


if __name__ == "__main__":
    main()
