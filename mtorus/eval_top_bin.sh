#!/bin/bash
#SBATCH --job-name=eval_top_bin
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --output=eval_top_bin_%j.log

source /cluster/apps/grlab/akerekes/conda/etc/profile.d/conda.sh
conda activate mgm2

python /cluster/work/grlab/projects/mtorus_modelling/MGM2/mtorus/eval_top_bin.py