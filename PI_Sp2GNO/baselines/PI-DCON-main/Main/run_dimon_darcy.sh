#!/bin/bash
#PBS -I
#PBS -lselect=1:ncpus=1:ngpus=1:centos=skylake
#PBS -lwalltime=00:30:00
#PBS -P souvik-am.spons
#PBS -q standard
#PBS -m bea

# Check if we're on a compute node
if [[ "$(hostname)" == *"login"* ]]; then
    echo "❌ DANGER: You are on a LOGIN NODE ($(hostname)). Execution aborted."
    echo "➜ Please submit this script with: qsub run_dimon_darcy.sh"
    exit 1
fi

# Activate conda environment
conda activate ~/GraphWNO
which python

# Navigate to working directory
cd /scratch/scai/phd/aiz228171/PI-Sp2GNO_review_1/PI_Sp2GNO/baselines/PI-DCON-main/Main

# Run the training
python3 exp_supervised_darcy.py --model DIMON
