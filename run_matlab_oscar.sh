#!/bin/bash

# Resource request
#SBATCH --time=48:00:00
####SBATCH --time=168:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=10G
#SBATCH --partition=batch
#SBATCH --output=/oscar/home/rcostasa/log_matlab.log2
#SBATCH --account=epscor-condo

#echo Remember to load python
#echo 'mamba activate '

module load matlab

echo Running ${1}

#python ${1} # valid_nextsim.py_sub2

cd /oscar/data/deeps/private/chorvat/santanarc/scripts/uo/

matlab-threaded -r "run ${1}; exit"

