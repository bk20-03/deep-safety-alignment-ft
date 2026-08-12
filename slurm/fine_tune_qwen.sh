#!/bin/bash
#SBATCH --job-name=deep-qwen
#SBATCH --account=aim_neural-7he0p8agska-default-gpu
#SBATCH --partition=gpu
#SBATCH --qos=intr
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/deep_qwen_%j.out
#SBATCH --error=logs/deep_qwen_%j.err

module purge
module load GCC/12.3.0
module load CUDA/12.1.1
module load cuDNN/8.9.2.26-CUDA-12.1.1

eval "$(/srv/software/easybuild/software/Anaconda3/2024.06-1/bin/conda shell.bash hook)"
conda activate safe_llama

export CUDA_HOME=$EBROOTCUDA
export CUDA_PATH=$EBROOTCUDA
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

cd /srv/lustre01/project/aim_neural-7he0p8agska/users/khadija.boukar/shallow-vs-deep-alignment

mkdir -p logs logs/qwen2.5-7b-deep-aligned1

echo "=== GPU CHECK ==="
nvidia-smi
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
echo "================="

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
    --logging_steps=1 \
    --num_train_epochs=10 \
    --gradient_checkpointing \
    --report_to=none \
    --torch_dtype=bfloat16 --bf16=True --bf16_full_eval=True \
    --save_strategy="epoch" \
    --sft_type="sft" \
    --safety_augmentation \
    --use_anchor \
    --anchor_batch_size_per_device 8 \
    --optim adamw_bnb_8bit