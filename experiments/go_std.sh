#!/bin/bash
# go_std.sh - crash/reboot-tolerant queue for the STANDARD KITTI split (3,711 train / 3,769 val; Chen et al. 3DOP).
# Run from the repository root.
# JOBS entries:  da:<loss>:<seed>  (Depth Anything; loss = uniform|box|dmask|mad)
#                a:<cfg>:<seed>    (model A joint ResNet-18 + uncertainty weighting; cfg = uniformunc|objawareunc|nov_dmask)
# Usage: GPU=0 JOBS="da:box:0 da:dmask:0" nohup bash go_std.sh > logs/q_std0.out 2>&1 &
cd "$(dirname "$0")"
mkdir -p logs models/da models/objdepth
# one BLAS/OpenMP thread per process: the LiDAR projection in every DataLoader worker otherwise spawns a thread
# per core, the CPU thrashes and the GPUs sit idle (seen on the 32-thread i9: GPU 0%, load avg 38)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "NO GPU visible to torch - not starting"; exit 1; }
for job in $JOBS; do
  IFS=: read kind cfg seed <<< "$job"
  if [ "$kind" = da ]; then
    final=models/da/da_${cfg}_s${seed}_last.pt; log=logs/da_${cfg}_s${seed}.log
    cmd="LOSS=$cfg SEED=$seed TAG=da_$cfg python train_da_kitti.py"
  elif [ "$kind" = madbg ]; then   # MAD band with background weight beta = cfg (Depth Anything-Small)
    final=models/da/da_mad_bg${cfg}_s${seed}_last.pt; log=logs/da_mad_bg${cfg}_s${seed}.log
    cmd="LOSS=mad BG_W=$cfg SEED=$seed TAG=da_mad_bg$cfg python train_da_kitti.py"
  elif [ "$kind" = dab ]; then   # Depth Anything V2-Base (larger model)
    final=models/da/dab_${cfg}_s${seed}_last.pt; log=logs/dab_${cfg}_s${seed}.log
    cmd="MODEL_ID=depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf LOSS=$cfg SEED=$seed TAG=dab_$cfg python train_da_kitti.py"
  else
    final=models/objdepth/${cfg}_s${seed}_last.pt; log=logs/a_${cfg}_s${seed}.log
    case $cfg in
      uniformunc)  cmd="OBJ_W=1 UNC=1 RUN_TAG=uniformunc  SEED=$seed python train_objdepth_unc.py" ;;
      objawareunc) cmd="OBJ_W=5 UNC=1 RUN_TAG=objawareunc SEED=$seed python train_objdepth_unc.py" ;;
      nov_dmask)   cmd="MODE=dmask RUN_TAG=nov_dmask SEED=$seed python train_kitti_nov.py" ;;
      nov_mad)     cmd="MODE=mad RUN_TAG=nov_mad SEED=$seed python train_kitti_nov.py" ;;
      *) echo "unknown cfg $cfg"; continue ;;
    esac
  fi
  [ -f "$final" ] && { echo "$(date '+%F %T') skip $job"; continue; }
  for try in $(seq 1 40); do
    echo "$(date '+%F %T') start $job (try $try) on GPU $GPU"
    env CUDA_VISIBLE_DEVICES=$GPU NUM_WORKERS=${NUM_WORKERS:-8} bash -c "$cmd" < /dev/null >> $log 2>&1
    rc=$?
    [ -f "$final" ] && { echo "$(date '+%F %T') DONE $job"; break; }
    echo "$(date '+%F %T') CRASH $job rc=$rc (try $try)" | tee -a logs/crashes.log
    sleep 30
  done
done
echo "$(date '+%F %T') std queue on GPU $GPU finished"
