#!/bin/bash

# Resource request
#SBATCH --time=48:00:00
####SBATCH --time=168:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=10G
#SBATCH --partition=batch
#SBATCH --output=/oscar/home/rcostasa/log_python.log
#SBATCH --account=epscor-condo

echo Remember to load python
echo 'mamba activate '

echo Running ${1}

python ${1} # valid_nextsim.py_sub2


