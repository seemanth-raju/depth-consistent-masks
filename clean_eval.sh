#!/bin/bash
# clean_eval.sh - re-score every standard-split model on the 3,006 validation frames that were never in the
# development validation set. Run from the repository root:  nohup bash clean_eval.sh > logs/clean_eval.out 2>&1 &
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VAL_SPLIT=val_clean.txt
python - <<'PY'
from pathlib import Path
st = Path("val.txt").read_text().split(); dev = set(Path("splits/dev_val.txt").read_text().split())
clean = [f for f in st if f not in dev]
Path("val_clean.txt").write_text("\n".join(clean)); print(len(clean), "clean validation frames")
PY
( CUDA_VISIBLE_DEVICES=0 TAGS=da_uniform,da_box,da_dmask,da_mad REF=da_box python da_eval.py > clean_da_small.txt 2>&1
  CUDA_VISIBLE_DEVICES=0 MODEL_ID=depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf TAGS=dab_box,dab_dmask,dab_mad REF=dab_box python da_eval.py > clean_da_base.txt 2>&1 ) &
( export CUDA_VISIBLE_DEVICES=1 TAGS=uniformunc,objawareunc,nov_dmask,nov_mad
  python mac_eval_breakdown.py > clean_a_breakdown.txt 2>&1
  REF=objawareunc python mac_eval_occlusion.py > clean_a_occlusion.txt 2>&1 ) &
wait
echo "CLEAN EVAL DONE $(date)"
