# Depth-Consistent Object Supervision (DC-Mask)

Code for *Depth-Consistent Object Supervision: Removing Background and Occluder Contamination from Box-Based Depth Losses*.

Box-weighted depth losses up-weight every pixel inside a 2D object box, but about a third of those pixels are background
or occluders. **DC-Mask** keeps the extra weight only on box pixels whose ground-truth depth is consistent with the
box's median depth. It needs no annotations beyond the boxes and depth already used for training, changes nothing in
the network and costs nothing at inference.

![Per-pixel depth error on KITTI: box weighting vs DC-Mask](assets/fig_qualitative.png)

## Repository layout

```
dcmask/          the method: depth-consistent masks, weight maps and the weighted L1 loss (standalone, documented)
tests/           small tests for dcmask
experiments/     the scripts that produced every number in the paper (training, evaluation, statistics, figures)
  splits/        development split lists;  train.txt / val.txt: standard KITTI split (Chen et al.)
  vkitti/        Virtual KITTI 2 data loader
assets/          figures
```

## Use DC-Mask in your own training code

```python
from dcmask import weight_map, weighted_l1

# depth_gt: (H, W) ground-truth depth, 0 where invalid;  boxes: [(x1, y1, x2, y2), ...] in the same pixel grid
w = weight_map(depth_gt, boxes, alpha=5.0, band="mad")    # band="fixed" for max(1.5 m, 0.15 * median)
loss = weighted_l1(pred, depth_gt, w)                     # sum(w |pred - gt|) / sum(w) over valid pixels
```

`beta` (default 1) sets the weight of box pixels the mask rejects; `beta=alpha` is plain box weighting.
Run the tests with `python -m pytest tests`.

## Setup

```bash
conda create -n dcmask python=3.10 -y && conda activate dcmask
pip install -r requirements.txt
```

Data (not included), relative to `experiments/`:

| Dataset | Expected location | Notes |
|---|---|---|
| KITTI object, training set | `kitti/training/{image_2,label_2,calib,velodyne}` | `kitti/mapping/` (devkit) only for `audit_split.py` |
| Virtual KITTI 2 (rgb, depth, textgt, instanceSegmentation) | `data/vkitti2/SceneXX/<variation>/...` | or set `VKITTI_ROOT` |

`train.txt` / `val.txt` are the standard KITTI split (3,711 / 3,769 frames; frame 005281 is unreadable in our copy
and skipped). `splits/dev_*.txt` is the drive-level development split used before the final evaluation.

Throughput tip: set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` (the LiDAR projection in every data-loader worker
otherwise oversubscribes the CPU) and keep the data on a fast local disk.

## Reproducing the paper

Run everything from `experiments/`. Queue scripts are crash-tolerant (they resume from the last finished epoch).
Losses: `uniform`, `box`, `dmask` (= fixed band), `mad` (= MAD band, default).

**Standard KITTI split**

```bash
cd experiments
python check_std.py                                                                   # data sanity check
GPU=0 JOBS="da:uniform:0 da:box:0 da:dmask:0 da:mad:0 ..." bash go_std.sh            # Depth Anything V2-Small, seeds 0-2
GPU=0 JOBS="dab:box:0 dab:dmask:0 dab:mad:0 ..." bash go_std.sh                       # Depth Anything V2-Base
GPU=1 JOBS="a:uniformunc:0 a:objawareunc:0 a:nov_dmask:0 a:nov_mad:0 ..." bash go_std.sh   # joint detection-depth model
GPU=0 JOBS="madbg:2:0 madbg:3:0 ..." bash go_std.sh                                   # background weight beta
TAGS=zeroshot,da_uniform,da_box,da_dmask,da_mad REF=da_box python da_eval.py
MODEL_ID=depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf TAGS=dab_box,dab_dmask,dab_mad REF=dab_box python da_eval.py
TAGS=uniformunc,objawareunc,nov_dmask,nov_mad python eval_joint_regions.py            # region errors
TAGS=uniformunc,objawareunc,nov_dmask,nov_mad python eval_joint_det.py                # detection mAP
TAGS=uniformunc,objawareunc,nov_dmask,nov_mad REF=objawareunc python eval_joint_objects.py   # per-object errors
bash clean_eval.sh                       # re-score on validation frames never used in development
python audit_split.py                    # drive-level split independence
python make_qual_kitti.py                # qualitative figure
```

**Virtual KITTI 2** (mask quality, matched-budget controls, instance-mask reference, all boxes)

```bash
cd experiments
python mask_quality_vk.py                                    # mask precision / recall / IoU vs instance masks
GPU=0 JOBS="uniform:0 box:0 dmask:0 mad:0 shrink:0 hist:0 oracle:0 rand_k:0 center_k:0 box_wk:0 ..." bash go_da_vk.sh
GPU=0 MATCH=mad TAG_SUFFIX=_madk JOBS="rand_k:0 rand_k:1 rand_k:2" bash go_da_vk.sh   # controls matched to the MAD band
GPU=0 ALL_BOXES=1 TAG_SUFFIX=_all JOBS="box:0 dmask:0 mad:0 ..." bash go_da_vk.sh     # train with all boxes
LOSS=rand_k STATS=300 python train_da_vk.py                  # per-image supervision budget of any loss
TAGS=da_uniform,da_box,da_dmask,da_mad,da_rand_k,da_center_k,da_box_wk,da_oracle REF=da_box python da_eval_vk.py
INSTANCE=1 TAGS_B=da_uniform,da_box,da_dmask,da_mad REF_B=da_box python vk_object_eval.py   # per-object, by box fill
GPU=0 JOBS="dmask:0 ..." bash go_nov.sh                      # joint model on Virtual KITTI 2
```

`python stats_all.py <eval_output.txt> <reference_tag> ...` prints mean, standard deviation, 95% confidence intervals
and Welch p-values for every metric of an evaluation log.

## Citation

```bibtex
@article{kurapati2026dcmask,
  title  = {Depth-Consistent Object Supervision: Removing Background and Occluder Contamination from Box-Based Depth Losses},
  author = {Kurapati, Seemanth Raju and Torlapati, Venkateswara Rao and Rao, Y. Venkata Raghava and Pilli, Veeraswami and Tadi, Prasad},
  year   = {2026},
  note   = {under review}
}
```

## License

MIT
