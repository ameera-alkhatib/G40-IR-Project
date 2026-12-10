#!/bin/bash
#SBATCH -p csedu
#SBATCH -A csedui00041
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH -o logs/react%j.out

cd /vol/csedu-nobackup/course/I00041_informationretrieval/users/amiraalkhatib
export HF_HOME=/vol/csedu-nobackup/course/I00041_informationretrieval/users/amiraalkhatib/.hf-cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
venv311/bin/python scripts/react_qwen.py --subset data/wiki2/subset300.txt --out runs/react_qwen.jsonl
