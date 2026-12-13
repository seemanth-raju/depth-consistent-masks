"""
eval_joint_objects.py - per-object depth error on KITTI val, split by visibility (paper 2's key test).

Object pixels are LiDAR points inside the object's 2D box whose GT depth lies within BAND metres (default 3)
of the object's 3D centre depth z from the KITTI label. This uses the label's own 3D position, so it is
independent of the training masks (box median) used by any model.

Categories (KITTI 'occluded' flag): visible-near (flag 0, z<20 m), visible-far (flag 0, z>=20 m),
occluded (flag 1 partly or 2 largely). Flag 3 (unknown) is skipped.

Per model: mean per-object AbsRel per category (mean over seeds), and, paired per object against REF
(default objawareunc = paper 1's best), the % of objects improved and the median relative change.

Run:  TAGS=uniform,objawareunc,nov_dmask,nov_runc,nov_both PYTORCH_ENABLE_MPS_FALLBACK=1 \
        python eval_joint_objects.py | tee eval_joint_objects.txt
"""
import os
import statistics as st
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from train_fusion2 import FusionNet
from train_joint_v2 import MEAN, STD, DEVICE, IMG_H, IMG_W
from kitti_dataset import ROOT, KittiJointDataset, load_split, CLASS_TO_ID

TAGS = os.environ.get("TAGS", "uniform,objawareunc,nov_dmask,nov_runc,nov_both").split(",")
REF = os.environ.get("REF", "objawareunc")
SEEDS = [0, 1, 2]
CKPT = os.path.join("models/objdepth", "{tag}_s{seed}_last.pt")
BAND = float(os.environ.get("BAND", "3.0"))
MIN_PX = 3
CATS = ["visible-near", "visible-far", "occluded"]


def read_objects(fid):
    out = []
    for line in (Path(ROOT) / "label_2" / f"{fid}.txt").read_text().splitlines():
        f = line.split()
        if not f or f[0] not in CLASS_TO_ID:
            continue
        occ, z = int(float(f[2])), float(f[13])
        if occ == 3 or z <= 0:
            continue
        cat = "occluded" if occ in (1, 2) else ("visible-near" if z < 20 else "visible-far")
        out.append((cat, [float(x) for x in f[4:8]], z))
    return out


def prepare(ds):
    """Per val frame: resized image + list of (cat, pixel mask, gt values). Done once, reused per model."""
    frames = []
    for i in range(len(ds)):
        d = ds[i]
        _, H0, W0 = d["image"].shape
        img = F.interpolate(d["image"][None], (IMG_H, IMG_W), mode="bilinear", align_corners=False)
        gt = F.interpolate(d["depth"][None, None], (IMG_H, IMG_W), mode="nearest")[0, 0].numpy()
        objs = []
        for cat, (x1, y1, x2, y2), z in read_objects(d["frame"]):
            a, b = int(max(0, x1 * IMG_W / W0)), int(max(0, y1 * IMG_H / H0))
            c, e = int(min(IMG_W, x2 * IMG_W / W0)), int(min(IMG_H, y2 * IMG_H / H0))
            if c <= a or e <= b:
                continue
            m = np.zeros((IMG_H, IMG_W), bool)
            g = gt[b:e, a:c]
            m[b:e, a:c] = (g > 1e-3) & (g < 80) & (np.abs(g - z) <= BAND)
            if m.sum() >= MIN_PX:
                objs.append((cat, m))
        if objs:
            frames.append((img, gt, objs))
    return frames


def per_object_errors(path, frames):
    model = FusionNet(mode="none").to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    errs, cats = [], []
    with torch.no_grad():
        for img, gt, objs in frames:
            pd, _, _, _, _ = model((img.to(DEVICE) - MEAN) / STD)
            p = np.clip(pd[0].float().cpu().numpy(), 1e-3, 80.0)
            rel = np.abs(p - gt) / np.maximum(gt, 1e-3)
            for cat, m in objs:
                errs.append(float(rel[m].mean())); cats.append(cat)
    return np.array(errs), np.array(cats)


def main():
    frames = prepare(KittiJointDataset(ROOT, load_split(os.environ.get("VAL_SPLIT", "val.txt"))))
    n_obj = sum(len(o) for _, _, o in frames)
    print(f"{len(frames)} val frames, {n_obj} objects (band {BAND} m, >= {MIN_PX} LiDAR px)", flush=True)
    res = {}
    for t in TAGS:
        for s in SEEDS:
            p = CKPT.format(tag=t, seed=s)
            if not os.path.exists(p):
                print(f"(missing {p} -- skipping)"); continue
            res[(t, s)] = per_object_errors(p, frames)
            e, c = res[(t, s)]
            print(f"{t:12s} s{s} | " + " | ".join(f"{k} {e[c == k].mean():.3f}" for k in CATS), flush=True)
    cats = next(iter(res.values()))[1]
    print("\ncounts: " + ", ".join(f"{k} {int((cats == k).sum())}" for k in CATS))

    print("\n=== mean per-object AbsRel (mean over seeds; lower is better) ===")
    print(f"{'model':12s} | " + " | ".join(f"{k:12s}" for k in CATS))
    for t in TAGS:
        rows = [res[(t, s)] for s in SEEDS if (t, s) in res]
        if rows:
            print(f"{t:12s} | " + " | ".join(f"{st.mean(float(e[c == k].mean()) for e, c in rows):12.4f}" for k in CATS))

    print(f"\n=== paired vs {REF} (same seed, same object): % objects improved | median change ===")
    for t in TAGS:
        if t == REF:
            continue
        pairs = [(res[(t, s)][0], res[(REF, s)][0]) for s in SEEDS if (t, s) in res and (REF, s) in res]
        if not pairs:
            continue
        new = np.concatenate([a for a, _ in pairs]); ref = np.concatenate([b for _, b in pairs])
        cc = np.concatenate([cats] * len(pairs))
        out = []
        for k in CATS:
            m = cc == k
            imp = 100 * float((new[m] < ref[m]).mean())
            med = 100 * float(np.median((new[m] - ref[m]) / np.maximum(ref[m], 1e-6)))
            out.append(f"{k} {imp:4.1f}% {med:+5.1f}%")
        print(f"{t:12s} ({len(pairs)} seeds) | " + " | ".join(out))


if __name__ == "__main__":
    main()
