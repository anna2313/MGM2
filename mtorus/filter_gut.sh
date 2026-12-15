#!/bin/bash
#SBATCH --job-name=filter_gut
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=16G
#SBATCH --output=filter_gut_%j.log

source /cluster/apps/grlab/akerekes/conda/etc/profile.d/conda.sh
conda activate mgm2

python /cluster/work/grlab/projects/mtorus_modelling/MGM2/mtorus/filter_gut.py