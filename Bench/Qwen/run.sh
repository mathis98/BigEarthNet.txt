#!/bin/bash

#SBATCH --job-name=qwen_cap_0-20k      # Job name
#SBATCH --cpus-per-task=16           # CPU cores per task
#SBATCH --partition=gpu

#SBATCH --gres=gpu:1                 # number of gpus per node
#SBATCH --output=log/%x_%j.out  # Standard output log (%j is the job ID)
#SBATCH --error=log/%x_%j.out   # Standard error log
#SBATCH --time 5-00:00:00              # maximum execution time (HH:MM:SS)

## SBATCH --constraint="H200-SXM5-141GB|A100-SXM4-80GB"

#SBATCH --nodes=1                    # nodes
#SBATCH --ntasks-per-node=1          # crucial - only 1 task per dist per node!
#

source /home/htc/madler/.zshrc
uv run main.py --start_idx 0 --end_idx 20_000
