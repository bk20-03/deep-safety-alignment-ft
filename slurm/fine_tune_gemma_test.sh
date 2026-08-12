#!/bin/bash
#SBATCH --job-name=deep-gemma_test_ft
#SBATCH --account=aim_neural-7he0p8agska-default-gpu
#SBATCH --partition=gpu
#SBATCH --qos=intr
#SBATCH --gres=gpu:1 
#SBATCH --time=01:00:00
#SBATCH --mem=64G                     
#SBATCH --output=logs/deep_gemma_test_ft_%j.out
#SBATCH --error=logs/deep_gemma_test_ft_%j.err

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



echo "=== GPU CHECK ==="
nvidia-smi
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
echo "================="




accelerate launch --config_file=accelerate_configs/single_gpu.yaml \
    --num_processes 1 \
    finetune.py \
    --model_name_or_path="logs/gemma-7b-it-deep-aligned/checkpoint-40" \
    --dataset_name="pure_bad" \
    --model_family="gemma" \
    --learning_rate=2e-5 \
    --per_device_train_batch_size=2 \
    --gradient_accumulation_steps=32 \
    --output_dir="logs/gemma-7b-it-deep-aligned-ft-attack" \
    --logging_steps=1 \
    --num_train_epochs=25 \
    --gradient_checkpointing \
    --report_to=none \
    --torch_dtype=bfloat16 --bf16=True --bf16_full_eval=True \
    --save_strategy="epoch" \
    --sft_type="soft_sft" \
    --beta=0.1 \
    --bias_factor=20 \
    --first_token_bias_factor=5 \
    --bias_length=5 \
    --use_warmup=True \
    --optim adamw_bnb_8bit