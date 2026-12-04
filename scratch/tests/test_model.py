"""Tests for model.py. The key one: your implementation must produce the same numbers as
Hugging Face's Llama when both hold the same weights. Run: pytest scratch/tests -v"""

import torch
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from model import Config, TinyLLM, load_hf, save_hf


def hf_reference(cfg):
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=cfg.vocab_size, hidden_size=cfg.dim, intermediate_size=cfg.ffn_dim,
        num_hidden_layers=cfg.n_layers, num_attention_heads=cfg.n_heads, num_key_value_heads=cfg.n_heads,
        max_position_embeddings=cfg.max_seq_len, rms_norm_eps=cfg.norm_eps, tie_word_embeddings=True,
        bos_token_id=None, eos_token_id=cfg.eos_id, pad_token_id=cfg.pad_id)).eval()


def test_parameter_count():
    assert TinyLLM(Config()).num_params() == 29_499_904  # same as the preamble's model


def test_matches_hugging_face_llama():
    """Load HF's random weights into your model: every output score must match."""
    torch.manual_seed(0)
    cfg = Config()
    hf, mine = hf_reference(cfg), TinyLLM(cfg).eval()
    mine.load_state_dict(hf.state_dict())  # fails if a parameter name or shape differs
    x = torch.randint(0, cfg.vocab_size, (2, 64))
    with torch.no_grad():
        expected = hf(x).logits
        got, _ = mine(x)
    assert torch.allclose(got, expected, atol=1e-4), f"max difference {(got - expected).abs().max():.2e}"


def test_no_peeking_at_future_tokens():
    """Changing token 10 must not change the outputs at positions 0-9 (causal attention)."""
    torch.manual_seed(0)
    model = TinyLLM(Config(n_layers=2)).eval()
    x = torch.randint(0, 8192, (1, 20))
    x2 = x.clone()
    x2[0, 10] = (x2[0, 10] + 1) % 8192
    with torch.no_grad():
        a, _ = model(x)
        b, _ = model(x2)
    assert torch.allclose(a[0, :10], b[0, :10], atol=1e-5)
    assert not torch.allclose(a[0, 10:], b[0, 10:])


def test_loss_ignores_masked_targets():
    torch.manual_seed(0)
    model = TinyLLM(Config(n_layers=1)).eval()
    x = torch.randint(0, 8192, (1, 8))
    y = torch.full((1, 8), -100)
    y[0, -1] = 5
    _, loss = model(x, y)
    logits, _ = model(x)
    expected = torch.nn.functional.cross_entropy(logits[0, -1:], torch.tensor([5]))
    assert torch.allclose(loss, expected, atol=1e-5)


def test_save_load_and_transformers_can_read_it(tmp_path):
    """save_hf output must load back into your model AND into transformers (for eval.py and demo.py)."""
    torch.manual_seed(0)
    model = TinyLLM(Config(n_layers=2)).eval()
    save_hf(model, str(tmp_path), tokenizer_dir=str(tmp_path / "none"))
    x = torch.randint(0, 8192, (1, 16))
    with torch.no_grad():
        expected, _ = model(x)
        back, _ = load_hf(str(tmp_path))
        mine, _ = back(x)
        theirs = AutoModelForCausalLM.from_pretrained(str(tmp_path)).eval()(x).logits
    assert torch.allclose(mine, expected, atol=1e-5)
    assert torch.allclose(theirs, expected, atol=1e-4)


def test_greedy_generation_matches_transformers():
    torch.manual_seed(0)
    cfg = Config(n_layers=2)
    hf, mine = hf_reference(cfg), TinyLLM(cfg).eval()
    mine.load_state_dict(hf.state_dict())
    x = torch.randint(2, cfg.vocab_size, (1, 5))
    with torch.no_grad():
        ref = hf.generate(x, max_new_tokens=12, do_sample=False, eos_token_id=None, pad_token_id=cfg.pad_id)
    got = mine.generate(x, 12)
    assert got.tolist() == ref.tolist()
