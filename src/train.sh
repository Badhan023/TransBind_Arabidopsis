#!/bin/bash
#SBATCH --job-name=arabidopsis_train
#SBATCH --account=torch_pr_132_general
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=slurm_logs/transbind_%j.out

# 1. Record start time (Unix timestamp in seconds)
start_time=$(date +%s)
echo "Job started at: $(date)"

# Activate micromamba properly
eval "$(/scratch/bd2866/bin/micromamba shell hook -s bash)"
micromamba activate transbind-greentf

cd /scratch/bd2866/TransBind_GreenTF/src

# 2. Run your training
python3 train.py

# 3. Record end time
end_time=$(date +%s)
echo "Job finished at: $(date)"

# 4. Calculate the difference
elapsed_seconds=$(( end_time - start_time ))

# Convert seconds to a readable HH:MM:SS format
duration=$(printf '%02d:%02d:%02d\n' $((elapsed_seconds/3600)) $((elapsed_seconds%3600/60)) $((elapsed_seconds%60)))

echo "------------------------------------"
echo "Total GPU Time Consumed: $duration"
echo "Total Seconds: $elapsed_seconds"
echo "------------------------------------"