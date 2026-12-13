#!/bin/bash
# go_nov.sh - crash-tolerant queue for paper-2 runs. One queue per GPU.
# Usage (in the repository root):
#   GPU=0 JOBS="dmask:0 dmask:1 dmask:2" nohup bash go_nov.sh > logs/q0.out 2>&1 &
# Each job is MODE:SEED. If the process crashes it resumes from the last finished epoch (RESUME=1).
cd "$(dirname "$0")"
mkdir -p logs
for job in $JOBS; do
  mode=${job%%:*}; seed=${job##*:}; tag=nov_$mode
  final=models/vkitti2/final_${tag}_s${seed}.pt
  [ -f "$final" ] && { echo "$(date '+%F %T') skip $tag s$seed (already done)"; continue; }
  for try in $(seq 1 40); do
    echo "$(date '+%F %T') start $tag s$seed (try $try) on GPU $GPU"
    CUDA_VISIBLE_DEVICES=$GPU MODE=$mode SEED=$seed TAG=$tag RESUME=1 NUM_WORKERS=${NUM_WORKERS:-4} \
      EPOCHS=${EPOCHS:-20} python run_vk_nov.py >> logs/nov_${tag}_s${seed}.log 2>&1
    rc=$?
    [ -f "$final" ] && { echo "$(date '+%F %T') DONE $tag s$seed"; break; }
    echo "$(date '+%F %T') CRASH $tag s$seed rc=$rc (try $try)" | tee -a logs/nov_crashes.log
    sleep 30
  done
done
echo "$(date '+%F %T') queue on GPU $GPU finished"
