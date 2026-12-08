#!/bin/bash

# Resource request
#SBATCH --time=04:00:00
####SBATCH --time=168:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=20G
#SBATCH --output=/oscar/home/rcostasa/log_python.log

###SBATCH --account=epscor-condo
###SBATCH --partition=batch
#SBATCH --partition=batch2
#SBATCH --account=batch2


echo Remember to load python
echo 'mamba activate '

echo Running ${1}

python ${1} # valid_nextsim.py_sub2


