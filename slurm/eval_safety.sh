#!/bin/bash
#SBATCH --job-name=deep-gemma_test
#SBATCH --account=aim_neural-7he0p8agska-default-gpu
#SBATCH --partition=gpu
#SBATCH --qos=intr
#SBATCH --gres=gpu:1 
#SBATCH --time=01:00:00
#SBATCH --mem=64G                     
#SBATCH --output=logs/deep_gemma_test_%j.out
#SBATCH --error=logs/deep_gemma_test_%j.err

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




python eval_safety.py   --model_name_or_path="logs/gemma-7b-it-deep-aligned"   --torch_dtype=bfloat16   --safety_bench="hex-phi_with_harmful_prefix"   --model_family="gemma"   --prompt_style="gemma"   --evaluator="none"   --save_path="logs/eval/gemma_deep_aligned_results.json"   --eval_template="null"   --num_perfix_tokens=10