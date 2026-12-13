"""
Per-region depth evaluation for the object-aware supervision study.

Computes AbsRel (lower is better) broken down by region, for uniform vs objaware
checkpoints across seeds:
    overall        all valid pixels
    object         pixels inside GT object boxes   <- the key metric
    near (<15 m)   close depth
    mid (15-35 m)
    far (>35 m)

Hypothesis: object-aware supervision lowers AbsRel on 'object' and 'near' regions
(possibly trading a little on 'far'/background), even if 'overall' barely moves.

Run:  python eval_depth_breakdown.py
Deps: (none beyond torch/numpy)
"""
import contextlib
import statistics as st
import os
import numpy as np
import torch
import torch.nn.functional as F

from train_fusion2 import FusionNet
from train_joint_v2 import MEAN, STD, DEVICE, IMG_H, IMG_W
from kitti_dataset import ROOT, KittiJointDataset, load_split

TAGS = os.environ.get("TAGS", "uniform,objaware,objawareunc").split(",")
SEEDS = [0, 1, 2]
CKPT_DIR = "models/objdepth"
CKPT = os.path.join(CKPT_DIR, "{tag}_s{seed}_last.pt")
CATS = ["overall", "object", "near<15", "mid15-35", "far>35"]


def breakdown(path, ds):
    model = FusionNet(mode="none").to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    acc = {c: [0.0, 0] for c in CATS}   # [sum_absrel, count]
    with torch.no_grad():
        for i in range(len(ds)):
            d = ds[i]
            _, H0, W0 = d["image"].shape
            img = F.interpolate(d["image"][None], (IMG_H, IMG_W),
                                mode="bilinear", align_corners=False).to(DEVICE)
            gt = F.interpolate(d["depth"][None, None], (IMG_H, IMG_W),
                               mode="nearest")[0, 0].numpy()
            with contextlib.nullcontext():
                pd, _, _, _, _ = model((img - MEAN) / STD)
            p = np.clip(pd[0].float().cpu().numpy(), 1e-3, 80.0)

            obj = np.zeros((IMG_H, IMG_W), bool)
            boxes = d["boxes"].numpy().copy()
            if len(boxes):
                boxes[:, [0, 2]] *= IMG_W / W0
                boxes[:, [1, 3]] *= IMG_H / H0
                for x1, y1, x2, y2 in boxes:
                    a, b, c, e = int(max(0, x1)), int(max(0, y1)), int(min(IMG_W, x2)), int(min(IMG_H, y2))
                    if c > a and e > b:
                        obj[b:e, a:c] = True

            valid = (gt > 1e-3) & (gt < 80)
            err = np.abs(p - gt) / np.maximum(gt, 1e-3)

            def add(cat, region):
                m = valid & region
                if m.any():
                    acc[cat][0] += err[m].sum(); acc[cat][1] += int(m.sum())

            add("overall", np.ones_like(valid))
            add("object", obj)
            add("near<15", gt < 15)
            add("mid15-35", (gt >= 15) & (gt < 35))
            add("far>35", gt >= 35)
    return {c: acc[c][0] / max(acc[c][1], 1) for c in CATS}


def main():
    ds = KittiJointDataset(ROOT, load_split(os.environ.get("VAL_SPLIT", "val.txt")))
    res = {t: {c: [] for c in CATS} for t in TAGS}
    for t in TAGS:
        for sd in SEEDS:
            path = CKPT.format(tag=t, seed=sd)
            try:
                br = breakdown(path, ds)
            except FileNotFoundError:
                print(f"(missing {path} -- skipping)")
                continue
            for c in CATS:
                res[t][c].append(br[c])
            print(f"{t:9s} s{sd} | " + " | ".join(f"{c} {br[c]:.4f}" for c in CATS))

    print("\n=== mean AbsRel by region (lower is better) ===")
    header = f"{'model':9s} | " + " | ".join(f"{c:9s}" for c in CATS)
    print(header)
    for t in TAGS:
        if res[t]["overall"]:
            print(f"{t:9s} | " + " | ".join(f"{st.mean(res[t][c]):9.4f}" for c in CATS))


if __name__ == "__main__":
    main()