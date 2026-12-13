"""eval_metrics_kitti.py - standard depth metrics on KITTI val for the object-aware study
(models/objdepth/{uniform,objaware}_s{0,1,2}_last.pt), overall and inside GT boxes. Pixel-pooled."""
import contextlib
import statistics as st
import torch
import torch.nn.functional as F
from train_fusion2 import FusionNet
from train_joint_v2 import MEAN, STD, DEVICE, IMG_H, IMG_W, MAX_DEPTH
from kitti_dataset import ROOT, KittiJointDataset, load_split

import os
TAGS = os.environ.get("TAGS", "uniform,objaware,objawareunc").split(",")
SEEDS = [0, 1, 2]
CKPT = "models/objdepth/{tag}_s{seed}_last.pt"
METRICS = ["absrel", "sqrel", "rmse", "rmselog", "d1", "d2", "d3"]


def new():
    return {k: 0.0 for k in ("ae", "sqr", "se", "sl", "d1", "d2", "d3", "n")}


def add(acc, p, g):
    if g.numel() == 0:
        return
    ratio = torch.max(p / g, g / p)
    acc["ae"] += ((p - g).abs() / g).sum().item()
    acc["sqr"] += (((p - g) ** 2) / g).sum().item()
    acc["se"] += ((p - g) ** 2).sum().item()
    acc["sl"] += ((torch.log(p) - torch.log(g)) ** 2).sum().item()
    acc["d1"] += (ratio < 1.25).sum().item()
    acc["d2"] += (ratio < 1.25 ** 2).sum().item()
    acc["d3"] += (ratio < 1.25 ** 3).sum().item()
    acc["n"] += g.numel()


def fin(acc):
    n = max(acc["n"], 1)
    return dict(absrel=acc["ae"] / n, sqrel=acc["sqr"] / n, rmse=(acc["se"] / n) ** 0.5,
                rmselog=(acc["sl"] / n) ** 0.5, d1=acc["d1"] / n, d2=acc["d2"] / n, d3=acc["d3"] / n)


@torch.no_grad()
def evaluate(path, ds):
    model = FusionNet(mode="none").to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    A = {"overall": new(), "object": new()}
    for i in range(len(ds)):
        s = ds[i]
        _, H0, W0 = s["image"].shape
        img = F.interpolate(s["image"][None], (IMG_H, IMG_W), mode="bilinear", align_corners=False).to(DEVICE)
        depth = F.interpolate(s["depth"][None, None], (IMG_H, IMG_W), mode="nearest")[0, 0].to(DEVICE).float()
        with contextlib.nullcontext():
            out = model((img - MEAN) / STD)
        pd = out[0][0].float().clamp(1e-3, MAX_DEPTH)
        valid = (depth > 1e-3) & (depth < MAX_DEPTH)
        objm = torch.zeros_like(valid)
        gtb = s["boxes"].clone()
        if len(gtb):
            gtb[:, [0, 2]] *= IMG_W / W0
            gtb[:, [1, 3]] *= IMG_H / H0
            for x1, y1, x2, y2 in gtb.tolist():
                objm[max(int(y1), 0):int(y2) + 1, max(int(x1), 0):int(x2) + 1] = True
        add(A["overall"], pd[valid], depth[valid])
        mo = valid & objm
        add(A["object"], pd[mo], depth[mo])
        if (i + 1) % 500 == 0:
            print(f"  ...{i + 1}/{len(ds)}", flush=True)
    return {f"{r}_{k}": v for r in A for k, v in fin(A[r]).items()}


def main():
    ds = KittiJointDataset(ROOT, load_split("val.txt"))
    res = {}
    for tag in TAGS:
        for sd in SEEDS:
            p = CKPT.format(tag=tag, seed=sd)
            print("evaluating", p, flush=True)
            res[(tag, sd)] = r = evaluate(p, ds)
            print(f"{tag} s{sd} | " + " ".join(f"{k} {v:.4f}" for k, v in r.items()), flush=True)
    show = [f"overall_{m}" for m in METRICS] + ["object_absrel", "object_rmse", "object_d1"]
    print("\n=== KITTI val, mean +- std over seeds ===")
    for tag in TAGS:
        cells = []
        for k in show:
            v = [res[(tag, sd)][k] for sd in SEEDS]
            cells.append(f"{k} {st.mean(v):.4f}+-{st.stdev(v):.4f}")
        print(f"{tag:9s} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
