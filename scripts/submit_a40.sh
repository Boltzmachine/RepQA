#!/bin/bash

#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=120G
#SBATCH --gpus=a40:1
#SBATCH --time=2-00:00:00
#SBATCH --job-name=patientllm
#SBATCH --output=outputs/slurms/%j.out


python "$@"


echo "$@"
