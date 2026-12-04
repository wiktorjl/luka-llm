"""Tests for train.py's data handling and learning. Run: pytest scratch/tests -v"""

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from model import Config, TinyLLM
from train import collate, encode_example, get_batch, lr_at


def test_targets_are_inputs_shifted_by_one():
    data = np.arange(1000, dtype=np.uint16)  # token i is simply the number i
    x, y = get_batch(data, batch_size=4, seq_len=16, gen=torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (4, 16)
    assert torch.equal(y, x + 1)  # at every position, the target is the next token


def tiny_tokenizer():
    vocab = {"<|endoftext|>": 0, "<|pad|>": 1, "<|q|>": 2, "<|a|>": 3, "Q": 4, "A": 5, "?": 6, "W": 7}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="Q"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(["<|endoftext|>", "<|pad|>", "<|q|>", "<|a|>"])
    return tok


def test_finetuning_grades_only_the_answer():
    tok = tiny_tokenizer()
    x, y = encode_example(tok, {"prompt": "<|q|> Q ?<|a|>", "completion": " W"}, eos_id=0, max_len=512)
    # full sequence: <|q|> Q ? <|a|> W <|endoftext|>  ->  input drops the last token, target drops the first
    assert x == [2, 4, 6, 3, 7]
    assert y == [-100, -100, -100, 7, 0]  # graded: "W" after <|a|>, then the end token after "W"


def test_padding_is_never_graded():
    X, Y = collate([([2, 4], [-100, 7]), ([2, 4, 6, 3], [-100, -100, 3, 7])], pad_id=1)
    assert X.tolist() == [[2, 4, 1, 1], [2, 4, 6, 3]]
    assert Y.tolist() == [[-100, 7, -100, -100], [-100, -100, 3, 7]]


def test_learning_rate_schedule():
    assert lr_at(0, 1000, 1e-3, 100, True) == 1e-3 / 100            # warmup starts small
    assert abs(lr_at(99, 1000, 1e-3, 100, True) - 1e-3) < 1e-12     # reaches the peak
    assert lr_at(999, 1000, 1e-3, 100, True) < 1e-6                 # cosine ends near zero
    assert lr_at(500, 1000, 1e-4, 0, False) == 1e-4                 # fine-tuning: flat


def test_can_memorize_one_batch():
    """The classic sanity check: a model that can't drive loss to ~0 on one repeated batch
    has a bug in the model, the loss or the optimizer step."""
    torch.manual_seed(0)
    model = TinyLLM(Config(vocab_size=64, dim=64, n_layers=2, n_heads=4, ffn_dim=128, max_seq_len=32))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, 64, (4, 32))
    y = torch.randint(0, 64, (4, 32))
    for _ in range(300):
        _, loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert loss.item() < 0.05, f"loss stuck at {loss.item():.3f}"
