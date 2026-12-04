# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "numpy", "tokenizers", "safetensors", "huggingface_hub"]
# ///
"""Run scratch/train.py on Hugging Face Jobs: download inputs from the Hub, train, upload results.

Your code reaches the job through a volume: `-v ./scratch:/code` copies the scratch/ folder into the
job at /code. This script is only the launcher; the training itself is your train.py and model.py.

  inputs:  NAME/tinyllm-scratch-data (dataset, from prepare_data.py)  [+ NAME/tinyllm-scratch-base to fine-tune]
  outputs: NAME/tinyllm-scratch-base | -closed | -open (models). Checkpoints are uploaded as training
           runs ("Training in progress, step N"), so you can sample a half-trained model, and the
           progression demo can replay them.

Launch from the project folder:
  hf jobs uv run -d -q --flavor a100-large --timeout 2h --secrets HF_TOKEN -v ./scratch:/code \
      scratch/job.py --stage pretrain --hf-user NAME
Extra arguments after the known ones go to train.py, e.g. --max-steps 2000.
"""

import argparse
import glob
import os
import subprocess
import sys
import time

from huggingface_hub import HfApi, snapshot_download

WORK = "/tmp/tinyllm"


def step_of(path):
    return int(path.rsplit("-", 1)[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pretrain", "closed", "open"], required=True)
    ap.add_argument("--hf-user", required=True)
    ap.add_argument("--code", default="/code", help="where -v mounted your scratch/ folder")
    args, extra = ap.parse_known_args()

    api = HfApi()
    name = {"pretrain": "base", "closed": "closed", "open": "open"}[args.stage]
    data_dir, out_root = os.path.join(WORK, "data"), os.path.join(WORK, "out")
    out_dir = os.path.join(out_root, name)

    # 1. inputs: the data bundle (only the files this stage needs) + the base model to fine-tune
    wanted = ["*.json", "*.bin"] if args.stage == "pretrain" else ["*.json", f"sft/{args.stage}_*.jsonl"]
    snapshot_download(f"{args.hf_user}/tinyllm-scratch-data", repo_type="dataset", local_dir=data_dir,
                      allow_patterns=wanted)
    cmd = [sys.executable, os.path.join(args.code, "train.py"), "--stage", args.stage,
           "--data", data_dir, "--out", out_root, *extra]
    if args.stage != "pretrain":
        base = os.path.join(WORK, "base")
        snapshot_download(f"{args.hf_user}/tinyllm-scratch-base", local_dir=base,
                          allow_patterns=["*.json", "*.safetensors"])
        cmd += ["--base", base]

    # 2. train, uploading each checkpoint as soon as it appears
    repo = f"{args.hf_user}/tinyllm-scratch-{name}"
    api.create_repo(repo, private=True, exist_ok=True)
    uploaded = set()

    def upload_new_checkpoints():
        for ckpt in sorted(glob.glob(os.path.join(out_dir, "checkpoint-*")), key=step_of):
            if ckpt not in uploaded:
                api.upload_folder(repo_id=repo, folder_path=ckpt,
                                  commit_message=f"Training in progress, step {step_of(ckpt)}")
                uploaded.add(ckpt)

    print("running:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd)
    while proc.poll() is None:
        time.sleep(20)
        upload_new_checkpoints()
    if proc.returncode != 0:
        sys.exit(f"train.py failed with exit code {proc.returncode}")
    upload_new_checkpoints()

    # 3. the final model (the newest commit = the finished model)
    api.upload_folder(repo_id=repo, folder_path=out_dir, commit_message="final model",
                      ignore_patterns=["checkpoint-*", "checkpoint-*/*", "tmp-*", "tmp-*/*"])
    print(f"pushed https://huggingface.co/{repo}", flush=True)


if __name__ == "__main__":
    main()
