# Tiny LLM — from scratch

The same three chapters as the preamble, with the model and the training loop written by hand in plain
PyTorch. Same data, tokenizer, architecture and hyperparameters, so the preamble's results are the
baseline to match: validation loss 1.116; closed-book 100% (trained) / 97.3% (held-out); open-book 97.8%.
The full guide is the "Tiny LLM from Scratch" doc.

Unzip inside your preamble project folder (luka-llm). It adds `scratch/` and updates `src/demo.py` and
`src/app.py` (new `--prefix` option; everything else unchanged).

## Files

| File | What it does |
| --- | --- |
| `scratch/model.py` | The model: embeddings, 8 transformer blocks (attention + feed-forward), output layer. Llama-style, Hugging Face-compatible weights |
| `scratch/train.py` | The training loop: pretraining from `.bin` files, fine-tuning with masked loss, evaluation, checkpoints |
| `scratch/prepare_data.py` | Builds `data/scratch/`: tokens as `train.bin` / `val.bin`, tokenizer, fine-tuning JSONL |
| `scratch/sample.py` | Generate text with your model.py; `--check-hf` compares against transformers |
| `scratch/job.py` | Runs train.py on HF Jobs: download inputs, train, upload checkpoints and the model |
| `scratch/tests/` | 11 tests: parity with Hugging Face's Llama, causality, masking, schedule, memorizing one batch |

To write the model yourself: `mv scratch/model.py scratch/model_reference.py`, write your own
`scratch/model.py`, and iterate until `pytest scratch/tests -v` passes. Same idea for the data functions
in train.py (`get_batch`, `encode_example`, `collate`, `lr_at`).

## Commands, in order

No placeholders: `$HF_USER` holds your username, `$PRETRAIN`/`$CLOSED`/`$OPEN` the job IDs.
In a new terminal: activate the venv and rerun the `HF_USER=` line; find job IDs with `hf jobs ls -a`.

### 0. Setup (in the preamble's project folder)

```bash
source .venv/bin/activate
uv pip install pytest
HF_USER=$(python -c "from huggingface_hub import whoami; print(whoami()['name'])")
echo $HF_USER
export HF_HUB_DISABLE_EXPERIMENTAL_WARNING=1
```

### 1. Prepare the data and upload it

```bash
python scratch/prepare_data.py
hf upload $HF_USER/tinyllm-scratch-data data/scratch . --repo-type dataset --private
```

### 2. Test the model and the data handling

```bash
pytest scratch/tests -v
python scratch/sample.py --model $HF_USER/tinyllm-base --prompt "Once upon a time" --check-hf
```

### 3. Smoke test on the laptop

```bash
python scratch/train.py --stage pretrain --smoke
python scratch/train.py --stage closed --smoke
python scratch/train.py --stage open --smoke
python src/demo.py --local out-scratch
```

### 4. Pretrain on HF Jobs (launch once)

```bash
PRETRAIN=$(hf jobs uv run -d -q --flavor a100-large --timeout 2h --secrets HF_TOKEN -v ./scratch:/code scratch/job.py --stage pretrain --hf-user $HF_USER | tail -1)
echo $PRETRAIN
hf jobs logs -f $PRETRAIN
```

### 5. Fine-tune on HF Jobs

```bash
hf jobs wait $PRETRAIN
CLOSED=$(hf jobs uv run -d -q --flavor a100-large --timeout 30m --secrets HF_TOKEN -v ./scratch:/code scratch/job.py --stage closed --hf-user $HF_USER | tail -1)
OPEN=$(hf jobs uv run -d -q --flavor a100-large --timeout 30m --secrets HF_TOKEN -v ./scratch:/code scratch/job.py --stage open --hf-user $HF_USER | tail -1)
echo $CLOSED $OPEN
hf jobs wait $CLOSED $OPEN
```

### 6. Evaluate and compare with the preamble

```bash
python src/eval.py --model $HF_USER/tinyllm-scratch-closed --data $HF_USER/tinyllm-closed --split train --limit 300
python src/eval.py --model $HF_USER/tinyllm-scratch-closed --data $HF_USER/tinyllm-closed --split test
python src/eval.py --model $HF_USER/tinyllm-scratch-open --data $HF_USER/tinyllm-open --split test
python src/demo.py --hf-user $HF_USER --prefix tinyllm-scratch
python src/demo.py --hf-user $HF_USER --prefix tinyllm-scratch --progression
```

### Alternative to 4–5: your own NVIDIA GPU

```bash
hf download $HF_USER/tinyllm-scratch-data --repo-type dataset --local-dir data/scratch
python scratch/train.py --stage pretrain
python scratch/train.py --stage closed
python scratch/train.py --stage open
python src/demo.py --local out-scratch
```

Out of memory on a 16 GB card: add `--batch 32 --grad-accum 2` to the pretrain line.
