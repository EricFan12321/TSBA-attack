#!/bin/bash -l
#SBATCH --partition=cpu-epyc-genoa
#SBATCH --job-name=experiment1
#SBATCH --nodes=1
#SBATCH --ntasks=1 #by default uses 1 CPU if --cpus-per-task is not specified
#SBATCH --cpus-per-task=2 # Request 32 CPU cores, adjust as needed
#SBATCH --mem=40G
#SBATCH --qos=short
#SBATCH --output="/home/user/eric123/LineWalker-attack/result1.out"
#SBATCH --error="/home/user/eric123/LineWalker-attack/error1.log"
#SBATCH --mail-type=END,FAIL # Send email on job END and FAIL
#SBATCH --mail-user=liming.fan333@gmail.com


# Navigate to your project directory
cd "/home/user/eric123/LineWalker-attack"

# Activate the myenv environment
conda activate linewalker


echo "Running CPU-only experiment"
python experiment1.py 

conda deactivate

