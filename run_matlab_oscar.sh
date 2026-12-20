#!/bin/bash

# Resource request
#SBATCH --time=24:00:00
####SBATCH --time=168:00:00
#SBATCH --nodes=1
#SBATCH --mem-per-cpu=20G
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --output=/oscar/home/rcostasa/log_matlab.log

#SBATCH --account=epscor-condo
#SBATCH --partition=batch
###SBATCH --partition=batch2
###SBATCH --account=batch2

#echo Remember to load python
#echo 'mamba activate '

module load matlab

echo Running ${1}

#python ${1} # valid_nextsim.py_sub2

cd /oscar/data/deeps/private/chorvat/santanarc/scripts/uo/

matlab-threaded -r "run ${1}; exit"

