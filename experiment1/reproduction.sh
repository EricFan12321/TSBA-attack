#!/bin/bash -l
#SBATCH --partition=gpu-a100
#SBATCH --job-name=HSJA-reproduction
#SBATCH --nodes=1
#SBATCH --ntasks=1 #by default uses 1 CPU if --cpus-per-task is not specified
#SBATCH --cpus-per-task=2 # Request 32 CPU cores, adjust as needed
#SBATCH --gpus=1
#SBATCH --mem=40G
#SBATCH --qos=short
#SBATCH --output="/home/user/eric123/LineWalker-attack/experiment1/result_reproduction.out"
#SBATCH --error="/home/user/eric123/LineWalker-attack/experiment1/error_reproduction.log"
#SBATCH --mail-type=END,FAIL # Send email on job END and FAIL
#SBATCH --mail-user=liming.fan333@gmail.com


# Navigate to your project directory
cd "/home/user/eric123/LineWalker-attack"

# Activate the myenv environment
conda activate linewalker


# Check GPU availability
echo "Checking GPU availability with nvidia-smi:"
nvidia-smi


# Run your Python script
python experiment1/reproduction.py 

conda deactivate


