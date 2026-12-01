#!/bin/bash
# Phase 8 (d): hindcasts of the fine-tuned control R1 on the EXTENDED set, so TailQM can
# be refitted on R1's own past forecasts (R1+TailQM). Same plan and dates as the R0
# hindcasts of Phase 7 (results/sets/ext/phase4/hindcast_plan.csv: 2018-2019, ~730 runs),
# written to results/sets/ext/phase4/hindcasts_R1/. One GPU per task, each a fixed share
# of the dates; resumable (submit again with the SAME number of tasks).
# ~730 runs at ~1.2-1.5 min -> ~7-9 h on 2 GPUs.
#
#   sbatch slurm/phase8_r1_hindcasts.sbatch                  (2 GPUs)
#   MODEL=R5 sbatch slurm/phase8_r1_hindcasts.sbatch         (another fine-tuned run)
#   tail -n 2 slurm/logs/p8hind_*_*.out
#SBATCH --job-name=p8hind
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/p8hind_%A_%a.out
#SBATCH --error=slurm/logs/p8hind_%A_%a.out
set -uo pipefail
source slurm/env.sh
export EXTREMES_SET=ext
MODEL="${MODEL:-R1}"
[ -f results/sets/ext/phase4/hindcast_plan.csv ] || {
  echo "plan missing - run: EXTREMES_SET=ext python scripts/40_hindcast_plan.py --years 2019 2018"; exit 1; }
[ -f "results/phase5/runs/${MODEL}/params_${MODEL}.ckpt" ] || {
  echo "missing results/phase5/runs/${MODEL}/params_${MODEL}.ckpt (the fine-tuned weights)"; exit 1; }
[ -f results/phase5/flux_stats.nc ] || { echo "missing results/phase5/flux_stats.nc"; exit 1; }
echo "== hindcasts of ${MODEL}, extended set"
python scripts/41_run_hindcasts.py --model "$MODEL" --shard "$SLURM_ARRAY_TASK_ID" --num-shards "$SLURM_ARRAY_TASK_COUNT"
echo "== finished $(date '+%F %T')"
