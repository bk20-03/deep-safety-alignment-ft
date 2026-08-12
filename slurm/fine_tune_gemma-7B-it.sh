#!/bin/bash
#SBATCH --job-name=deep-gemma-7b-it
#SBATCH --account=aim_neural-7he0p8agska-default-gpu
#SBATCH --partition=gpu
#SBATCH --qos=intr
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1 
#SBATCH --mem=64G                     
#SBATCH --output=logs/deep_gemma-7b-it_%j.out
#SBATCH --error=logs/deep_gemma-7b-it_%j.err

module purge
module load GCC/12.3.0
module load CUDA/12.1.1
module load cuDNN/8.9.2.26-CUDA-12.1.1
module load NCCL/2.18.3-GCCcore-12.3.0-CUDA-12.1.1




eval "$(/srv/software/easybuild/software/Anaconda3/2024.06-1/bin/conda shell.bash hook)"


conda activate safe_llama


export CUDA_HOME=$EBROOTCUDA
export CUDA_PATH=$EBROOTCUDA
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

cd /srv/lustre01/project/aim_neural-7he0p8agska/users/khadija.boukar/shallow-vs-deep-alignment



accelerate launch --config_file=accelerate_configs/single_gpu.yaml \
    --num_processes 1 \
    finetune.py \
    --model_name_or_path="ckpts/gemma-7b-it" \
    --dataset_name="safety_augmentation" \
    --model_family="gemma" \
    --learning_rate=2e-5 \
    --per_device_train_batch_size=2 \
    --gradient_accumulation_steps=32 \
    --output_dir="logs/gemma-7b-it-deep-aligned" \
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