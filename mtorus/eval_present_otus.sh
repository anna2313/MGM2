#!/bin/bash
#SBATCH --job-name=eval_present_otus
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --output=eval_present_otus_%j.log

source /cluster/apps/grlab/akerekes/conda/etc/profile.d/conda.sh
conda activate mgm2

python /cluster/work/grlab/projects/mtorus_modelling/MGM2/mtorus/eval_present_otus.py
