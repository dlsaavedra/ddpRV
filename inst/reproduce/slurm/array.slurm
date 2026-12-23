#!/bin/bash
# SLURM template for NLHPC (Leftraru). Run from the reproduce directory, after
# `mkdir -p logs results`. Options given to sbatch override the defaults below.
#   sbatch --array=1-256 -c 1  -t 0-06:00:00 slurm/array.slurm eeg_evidence.R
#   sbatch --array=1-21  -c 20 -t 2-00:00:00 slurm/array.slurm check_mixing.R
#   sbatch --array=1-384 -c 20 -t 1-00:00:00 slurm/array.slurm scenario1.R
#   sbatch --array=1-48  -c 20 -t 3-00:00:00 slurm/array.slurm scenario2.R
#   sbatch --array=1-4   -c 20 -t 1-00:00:00 slurm/array.slurm scenario3.R
#   sbatch --array=1-24  -c 1  -t 3-00:00:00 slurm/array.slurm eeg.R
# Scripts that run replicates use all the cores requested (-c); eeg_evidence.R
# and eeg.R use one core per task.
#SBATCH --job-name=ddpRV
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem-per-cpu=2000
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%A_%a.out
module load R                     # use the module name shown by `module spider R`
export OMP_NUM_THREADS=1          # one BLAS/OpenMP thread per R process
export OPENBLAS_NUM_THREADS=1
export DDPRV_RESULTS=${DDPRV_RESULTS:-$PWD/results}
Rscript "$@"
