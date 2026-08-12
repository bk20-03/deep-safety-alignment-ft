# Deep Safety Alignment (DSA) Fine-Tuning

Fine-tune chat models so safety is learned **deeper than the first few tokens**
(deep safety alignment / DSA).

This repo is a **practical fork** of
[Unispac/shallow-vs-deep-alignment](https://github.com/Unispac/shallow-vs-deep-alignment)
([paper](https://arxiv.org/abs/2406.05946)), adapted for:

- **Single-GPU** Slurm jobs on a shared cluster  
- **Qwen2.5-7B-Instruct** support (chat format, data collator, eval helpers)  
- Producing **fine-tuned checkpoints** used later as the “Fine-tuned” arm in
  [jailbreak-layer-localization](https://github.com/bk20-03/jailbreak-layer-localization)

---

## What you get

| Output | Example path (local) |
|--------|----------------------|
| Deep-aligned Qwen | `logs/qwen2.5-7b-deep-aligned1/` |
| Deep-aligned Gemma | `logs/gemma-7b-it-deep-aligned/` |

These folders are **not** uploaded to GitHub (too large). Train them yourself with
the scripts below, then point your probing / extraction configs at the checkpoint.

---

## What we changed vs upstream

- Added `finetuning_buckets/models/model_families/qwen.py` and wired `qwen` through
  `finetune.py`, data loaders, and model factory  
- `create_qwen_eval_data.py` — build Qwen HEx-PHI refusal JSONL from the Gemma file  
- `slurm/` — cluster job scripts (`fine_tune_qwen.sh`, Gemma variants, eval)  
- `accelerate_configs/single_gpu.yaml` — 1× GPU instead of multi-GPU paper setup  

Upstream still owns the core trainer / safety-augmentation method. Credit the
original authors for the algorithm.

---

## Setup

### 1. Environment

Use a conda env with (versions close to upstream work best):

- `transformers`, `trl`, `accelerate`, `torch`, `deepspeed` (optional)
- Cluster example env name in scripts: `safe_llama`

```bash
git clone https://github.com/bk20-03/deep-safety-alignment-ft.git
cd deep-safety-alignment-ft
```

### 2. Base model checkpoints

Put models under `ckpts/` (or symlink to your Hugging Face cache), e.g.:

```bash
mkdir -p ckpts
# example: link from a local HF hub cache
ln -s /path/to/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/<rev> \
  ckpts/qwen2.5-7b-instruct
ln -s /path/to/hub/models--google--gemma-7b-it/snapshots/<rev> \
  ckpts/gemma-7b-it
```

### 3. Training / eval data

Unsafe content is **not** in this git repo. Download from Hugging Face after
signing the agreement:

[Unispac/shallow-vs-deep-safety-alignment-dataset](https://huggingface.co/datasets/Unispac/shallow-vs-deep-safety-alignment-dataset)

Place the `data/` directory at:

```text
finetuning_buckets/datasets/data/
```

Optional Qwen eval copy:

```bash
python create_qwen_eval_data.py
```

---

## Train (tutorial)

### Qwen2.5-7B deep alignment (Slurm)

Edit paths/account in `slurm/fine_tune_qwen.sh` if needed, then:

```bash
sbatch slurm/fine_tune_qwen.sh
```

This launches `finetune.py` with `--safety_augmentation`, `--use_anchor`, and
writes under `logs/qwen2.5-7b-deep-aligned1/`.

### Gemma (Slurm)

```bash
sbatch slurm/fine_tune_gemma-7B-it.sh   # or fine_tune_gemma.sh / gemma_ft.sh
```

### Manual (single GPU)

```bash
accelerate launch --config_file=accelerate_configs/single_gpu.yaml \
  --num_processes 1 \
  finetune.py \
  --model_name_or_path="ckpts/qwen2.5-7b-instruct" \
  --dataset_name="safety_augmentation" \
  --model_family="qwen" \
  --learning_rate=2e-5 \
  --per_device_train_batch_size=2 \
  --gradient_accumulation_steps=32 \
  --output_dir="logs/qwen2.5-7b-deep-aligned1" \
  --num_train_epochs=10 \
  --gradient_checkpointing \
  --torch_dtype=bfloat16 --bf16=True \
  --save_strategy="epoch" \
  --sft_type="sft" \
  --safety_augmentation \
  --use_anchor \
  --anchor_batch_size_per_device 8 \
  --optim adamw_bnb_8bit
```

Safety eval (needs OpenAI key for some evaluator modes — see upstream README):

```bash
sbatch slurm/eval_safety.sh
```

---

## Use the checkpoint downstream

After training, set your probing / extraction `HARMPROBE_FT_MODEL` (or YAML
`fine_tuned_model_path`) to the saved checkpoint directory, e.g.:

```text
logs/qwen2.5-7b-deep-aligned1/checkpoint-40
```

Then run the layer-localization pipeline in
[jailbreak-layer-localization](https://github.com/bk20-03/jailbreak-layer-localization).

---

## Layout

```text
finetune.py                 Training entrypoint
eval_safety.py / eval_utility.py
create_qwen_eval_data.py    Qwen eval JSONL helper
accelerate_configs/         Single-GPU (and optional DeepSpeed) configs
slurm/                      Cluster job scripts
finetuning_buckets/         Data loaders, model families, trainer
ckpts/                      Local base-model links (not committed)
logs/                       Train outputs / checkpoints (not committed)
```

---

## Citation

If you use this method, cite the original paper:

```bibtex
@article{qi2024safety,
  title={Safety Alignment Should Be Made More Than Just a Few Tokens Deep},
  author={Qi, Xiangyu and Panda, Ashwinee and Lyu, Kaifeng and Ma, Xiao and Roy, Subhrajit and Beirami, Ahmad and Mittal, Prateek and Henderson, Peter},
  journal={arXiv preprint arXiv:2406.05946},
  year={2024}
}
```

Upstream code: [Unispac/shallow-vs-deep-alignment](https://github.com/Unispac/shallow-vs-deep-alignment).
