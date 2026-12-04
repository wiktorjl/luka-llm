"""The tiny LLM, written from scratch in plain PyTorch.

Same architecture as the preamble's model (Llama-style, 29.5M parameters), with the same parameter
names, so this file can:
  - load the preamble's trained weights and produce identical output (load_hf)
  - save in Hugging Face format, so src/eval.py, src/demo.py and src/app.py work unchanged (save_hf)

Shapes in comments: B = batch size, T = tokens per sequence, C = model width (512),
H = attention heads (8), D = width per head (64), V = vocabulary size (8,192).
"""

import json
import os
import shutil
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 8192
    dim: int = 512          # width of every token's vector ("hidden size")
    n_layers: int = 8       # transformer blocks stacked
    n_heads: int = 8        # attention heads per block
    ffn_dim: int = 1376     # width inside the feed-forward network
    max_seq_len: int = 512  # context window
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    eos_id: int = 0         # <|endoftext|>
    pad_id: int = 1         # <|pad|>


# ------------------------------------------------------------------------------------- building blocks

class RMSNorm(nn.Module):
    """Rescale each token's vector to a steady size, then apply a learned per-channel gain.
    Keeps numbers in a stable range as they pass through many layers."""

    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()  # do the math in float32 for stability, even under bf16
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rope_tables(cfg, device):
    """Precompute cos/sin tables for rotary position embeddings (RoPE): (T_max, D)."""
    d = cfg.dim // cfg.n_heads
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, d, 2, device=device).float() / d))
    angles = torch.outer(torch.arange(cfg.max_seq_len, device=device).float(), inv_freq)  # (T_max, D/2)
    angles = torch.cat([angles, angles], dim=-1)                                          # (T_max, D)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate pairs of channels by an angle that grows with position. After this, the dot product
    of a query and a key depends on how far apart the two tokens are: that is how the model knows order."""
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


class Attention(nn.Module):
    """Each token builds a query ("what am I looking for?"), a key ("what do I contain?") and a value
    ("what do I pass on?"). A token's output is a weighted average of the values of itself and every
    EARLIER token, weighted by how well its query matches their keys. Several heads do this in parallel."""

    def __init__(self, cfg):
        super().__init__()
        self.n_heads, self.head_dim = cfg.n_heads, cfg.dim // cfg.n_heads
        self.q_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.o_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        # (B, T, C) -> (B, H, T, D): split the width into H heads of D channels each
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        # softmax(q·k / sqrt(D)) · v, with a causal mask so no token can see the future
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # (B, H, T, D)
        out = out.transpose(1, 2).reshape(B, T, C)                     # heads back side by side
        return self.o_proj(out)


class FeedForward(nn.Module):
    """Per-token computation (SwiGLU): expand to ffn_dim, gate, shrink back. Attention moves
    information between tokens; this is where each token's vector gets transformed."""

    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.dim, cfg.ffn_dim, bias=False)
        self.up_proj = nn.Linear(cfg.dim, cfg.ffn_dim, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_dim, cfg.dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    """One transformer layer. Each sublayer ADDS its result to the running vector (the residual
    stream) instead of replacing it, so information and gradients flow straight through 8 layers."""

    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.mlp = FeedForward(cfg)

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Backbone(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.dim)  # token ID -> vector (a lookup table)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)


# ------------------------------------------------------------------------------------- the model

class TinyLLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.model = Backbone(cfg)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)  # vector -> a score per vocab token
        self.lm_head.weight = self.model.embed_tokens.weight  # tied: input and output share one table
        cos, sin = rope_tables(cfg, device="cpu")
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)  # small random numbers: the model knows nothing yet

    def num_params(self):
        return sum(p.numel() for p in self.parameters())  # shared (tied) weights are counted once

    def forward(self, idx, targets=None):
        """idx: (B, T) token IDs. targets: (B, T) the correct NEXT token at each position, or -100 where
        the position should not be graded. Returns (logits (B, T, V), loss or None)."""
        T = idx.shape[1]
        assert T <= self.cfg.max_seq_len, f"sequence of {T} tokens exceeds the {self.cfg.max_seq_len} context"
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        x = self.model.embed_tokens(idx)  # (B, T, C)
        for layer in self.model.layers:
            x = layer(x, cos, sin)
        logits = self.lm_head(self.model.norm(x))  # (B, T, V)
        loss = None
        if targets is not None:
            # average "surprise" at the correct next token; -100 positions are skipped
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.0, top_k=None, stop_id=None):
        """Append one token at a time. temperature 0 = always the most likely token (greedy).
        No KV cache: every step re-reads the whole sequence. Simple, and fast enough at this size."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.max_seq_len:])
            logits = logits[:, -1, :]  # scores for the next token only
            if temperature == 0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    kth = torch.topk(logits, top_k).values[:, -1, None]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
            if stop_id is not None and (nxt == stop_id).all():
                break
        return idx


# ------------------------------------------------------------------------------------- Hugging Face format

def hf_config(cfg):
    """config.json that transformers reads as a LlamaForCausalLM: lets src/eval.py and src/demo.py load our models."""
    return {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "dtype": "float32",
        "vocab_size": cfg.vocab_size, "hidden_size": cfg.dim, "intermediate_size": cfg.ffn_dim,
        "num_hidden_layers": cfg.n_layers, "num_attention_heads": cfg.n_heads,
        "num_key_value_heads": cfg.n_heads, "head_dim": cfg.dim // cfg.n_heads,
        "max_position_embeddings": cfg.max_seq_len, "rms_norm_eps": cfg.norm_eps,
        "rope_parameters": {"rope_theta": cfg.rope_theta, "rope_type": "default"},
        "hidden_act": "silu", "attention_bias": False, "mlp_bias": False, "tie_word_embeddings": True,
        "bos_token_id": None, "eos_token_id": cfg.eos_id, "pad_token_id": cfg.pad_id,
        "initializer_range": 0.02, "use_cache": True,
    }


def config_from_hf(d):
    rope = d.get("rope_parameters") or {}
    return Config(vocab_size=d["vocab_size"], dim=d["hidden_size"], n_layers=d["num_hidden_layers"],
                  n_heads=d["num_attention_heads"], ffn_dim=d["intermediate_size"],
                  max_seq_len=d["max_position_embeddings"],
                  rope_theta=rope.get("rope_theta", d.get("rope_theta", 10000.0)),
                  norm_eps=d.get("rms_norm_eps", 1e-6), eos_id=d.get("eos_token_id", 0),
                  pad_id=d.get("pad_token_id", 1))


def save_hf(model, out_dir, tokenizer_dir):
    """Write model.safetensors + config.json + tokenizer files in Hugging Face's layout."""
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    sd = {k: v.detach().to("cpu", torch.float32).contiguous()
          for k, v in model.state_dict().items() if k != "lm_head.weight"}  # tied copy: stored once
    save_file(sd, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(hf_config(model.cfg), f, indent=2)
    with open(os.path.join(out_dir, "generation_config.json"), "w") as f:
        json.dump({"eos_token_id": model.cfg.eos_id, "pad_token_id": model.cfg.pad_id}, f, indent=2)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        src = os.path.join(tokenizer_dir, name)
        if os.path.exists(src) and os.path.abspath(src) != os.path.abspath(os.path.join(out_dir, name)):
            shutil.copy(src, out_dir)
    cfg_path = os.path.join(out_dir, "tokenizer_config.json")
    if not os.path.exists(cfg_path):  # what transformers needs to know about our special tokens
        with open(cfg_path, "w") as f:
            json.dump({"backend": "tokenizers", "tokenizer_class": "TokenizersBackend",
                       "eos_token": "<|endoftext|>", "pad_token": "<|pad|>",
                       "extra_special_tokens": ["<|q|>", "<|a|>", "<|ctx|>"],
                       "model_max_length": model.cfg.max_seq_len}, f, indent=2)


def load_hf(path, device="cpu"):
    """Load a model saved by save_hf, by the preamble, or from the Hub (e.g. 'xseedo/tinyllm-base')."""
    from safetensors.torch import load_file
    if not os.path.isdir(path):
        from huggingface_hub import snapshot_download
        path = snapshot_download(path, allow_patterns=["*.json", "*.safetensors"])
    with open(os.path.join(path, "config.json")) as f:
        model = TinyLLM(config_from_hf(json.load(f)))
    sd = load_file(os.path.join(path, "model.safetensors"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}, f"weights don't match: {missing} {unexpected}"
    return model.to(device).eval(), path
