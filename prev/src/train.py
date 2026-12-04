# /// script
# dependencies = ["trl>=1.16", "transformers>=5", "datasets", "trackio"]
# ///
import sys
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, LlamaConfig
from trl import SFTConfig, SFTTrainer

USER = "your-hf-username"
STAGE = sys.argv[1]                                    # pretrain | closed | open
OUT = {"pretrain": "base", "closed": "closed", "open": "open"}[STAGE]

tok = AutoTokenizer.from_pretrained(f"{USER}/tinyllm-tokenizer")

if STAGE == "pretrain":
    config = LlamaConfig(
        vocab_size=len(tok), hidden_size=512, intermediate_size=1376,
        num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=8,
        max_position_embeddings=512, tie_word_embeddings=True,
        bos_token_id=None, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    model = AutoModelForCausalLM.from_config(config)   # random weights, 29.5M params
    data = load_dataset(f"{USER}/tinyllm-pretrain")    # splits: train, validation
    train, evalset = data["train"], data["validation"].select(range(5000))
    stage_args = dict(packing=True, packing_strategy="wrapped", learning_rate=1e-3,
                      lr_scheduler_type="cosine", warmup_steps=300, num_train_epochs=1,
                      per_device_train_batch_size=64, eval_steps=1000)
else:
    model = AutoModelForCausalLM.from_pretrained(f"{USER}/tinyllm-base")
    data = load_dataset(f"{USER}/tinyllm-{STAGE}")     # splits: train, test
    train, evalset = data["train"], data["test"]
    stage_args = dict(learning_rate=1e-4, num_train_epochs=4,
                      per_device_train_batch_size=32, eval_steps=50)

args = SFTConfig(
    output_dir=f"out/{OUT}", max_length=512, bf16=True,
    gradient_checkpointing=False,  # SFTConfig defaults to True; it only slows a tiny model
    eval_strategy="steps", per_device_eval_batch_size=64,
    logging_steps=50, save_steps=1000,
    report_to="trackio", run_name=f"tinyllm-{OUT}",
    push_to_hub=True, hub_model_id=f"{USER}/tinyllm-{OUT}", hub_private_repo=True,
    **stage_args)

trainer = SFTTrainer(model=model, args=args, train_dataset=train, eval_dataset=evalset,
                     processing_class=tok)
trainer.train()
trainer.push_to_hub()  # final weights + tokenizer