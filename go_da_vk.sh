#!/bin/bash
# go_da_vk.sh - crash-tolerant queue: Depth Anything V2-Small on Virtual KITTI 2. JOBS="loss:seed ..."
# losses: uniform box dmask shrink mad hist oracle rand_k center_k box_wk (see train_da_vk.py)
# Usage (in the repository root):
#   GPU=1 nohup bash go_da_vk.sh > logs/q_da.out 2>&1 &
# A crash resumes the run from its last finished epoch (train_da_vk.py keeps a resume checkpoint).
cd "$(dirname "$0")"
mkdir -p logs models/da_vk
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "NO GPU visible to torch - not starting (check nvidia-smi / conda env)"; exit 1; }
JOBS=${JOBS:-"uniform:0 box:0 dmask:0 uniform:1 box:1 dmask:1 uniform:2 box:2 dmask:2"}
for job in $JOBS; do
  loss=${job%%:*}; seed=${job##*:}; tag=da_${loss}${TAG_SUFFIX}
  final=models/da_vk/${tag}_s${seed}_last.pt
  [ -f "$final" ] && { echo "$(date '+%F %T') skip $tag s$seed"; continue; }
  for try in $(seq 1 40); do
    echo "$(date '+%F %T') start $tag s$seed (try $try) on GPU $GPU"
    CUDA_VISIBLE_DEVICES=$GPU LOSS=$loss SEED=$seed TAG=$tag NUM_WORKERS=${NUM_WORKERS:-4} \
      python train_da_vk.py < /dev/null >> logs/da_vk_${tag}_s${seed}.log 2>&1
    rc=$?
    [ -f "$final" ] && { echo "$(date '+%F %T') DONE $tag s$seed"; break; }
    echo "$(date '+%F %T') CRASH $tag s$seed rc=$rc (try $try)" | tee -a logs/da_vk_crashes.log
    sleep 30
  done
done
echo "$(date '+%F %T') DA queue on GPU $GPU finished"
