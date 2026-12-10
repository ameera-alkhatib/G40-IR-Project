#!/bin/bash
#SBATCH -p csedu
#SBATCH -A csedui00041
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --time=10:00:00
#SBATCH -o logs/encodebge%j.out

cd /vol/csedu-nobackup/course/I00041_informationretrieval/users/amiraalkhatib
export HF_HOME=/vol/csedu-nobackup/course/I00041_informationretrieval/users/amiraalkhatib/.hf-cache
venv311/bin/python scripts/encode_bge.py
