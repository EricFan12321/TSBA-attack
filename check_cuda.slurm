#!/bin/bash
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --nodelist=gpu06   # Use actual GPU node name if available

nvcc --version
nvidia-smi
