"""da_eval.py - evaluate Depth Anything V2-Small runs (zero-shot + fine-tuned) on our KITTI val split.

Prints per model: standard metrics on all LiDAR pixels (AbsRel, SqRel, RMSE, d<1.25), AbsRel in GT boxes and by
distance band, per-object AbsRel by visibility (label-anchored, as eval_joint_objects.py), and a paired comparison
(% objects improved) against REF.
Run: TAGS=zeroshot,da_uniform,da_box,da_dmask REF=da_box PYTORCH_ENABLE_MPS_FALLBACK=1 python da_eval.py | tee da_eval.txt
"""
import os
import statistics as st
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForDepthEstimation
from kitti_dataset import ROOT, KittiJointDataset, load_split, CLASS_TO_ID

MODEL_ID = os.environ.get("MODEL_ID", "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf")
TAGS = os.environ.get("TAGS", "zeroshot,da_uniform,da_box,da_dmask").split(",")
REF = os.environ.get("REF", "da_box")
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2").split(",")]
H, W, MAX_D, BAND = 266, 868, 80.0, 3.0
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CATS = ["visible-near", "visible-far", "occluded"]


def objects(fid, W0, H0, gt):
    out = []
    for line in (Path(ROOT) / "label_2" / f"{fid}.txt").read_text().splitlines():
        f = line.split()
        if not f or f[0] not in CLASS_TO_ID:
            continue
        occ, z = int(float(f[2])), float(f[13])
        x1, y1, x2, y2 = (float(v) for v in f[4:8])
        a, b = int(max(0, x1 * W / W0)), int(max(0, y1 * H / H0))
        c, e = int(min(W, x2 * W / W0)), int(min(H, y2 * H / H0))
        if c <= a or e <= b:
            continue
        box = np.zeros((H, W), bool); box[b:e, a:c] = True
        if occ == 3 or z <= 0:
            out.append((None, None, box)); continue
        cat = "occluded" if occ in (1, 2) else ("visible-near" if z < 20 else "visible-far")
        g = gt[b:e, a:c]
        m = np.zeros((H, W), bool)
        m[b:e, a:c] = (g > 1e-3) & (g < MAX_D) & (np.abs(g - z) <= BAND)
        out.append((cat if m.sum() >= 3 else None, m, box))
    return out


def evaluate(model, ds):
    model.eval()
    s = dict(absrel=0.0, sqrel=0.0, sq=0.0, a1=0.0, n=0)
    reg = {k: [0.0, 0] for k in ["box", "near<15", "mid15-35", "far>35"]}
    per_obj, cats = [], []
    with torch.no_grad():
        for i in range(len(ds)):
            d = ds[i]
            _, H0, W0 = d["image"].shape
            img = F.interpolate(d["image"][None], (H, W), mode="bilinear", align_corners=False).to(DEV)
            gt = F.interpolate(d["depth"][None, None], (H, W), mode="nearest")[0, 0].numpy()
            pd = model(pixel_values=(img - MEAN.to(DEV)) / STD.to(DEV)).predicted_depth
            if pd.shape[-2:] != (H, W):
                pd = F.interpolate(pd[:, None], (H, W), mode="bilinear", align_corners=False)[:, 0]
            p = np.clip(pd[0].float().cpu().numpy(), 1e-3, MAX_D)
            v = (gt > 1e-3) & (gt < MAX_D)
            rel = np.abs(p - gt) / np.maximum(gt, 1e-3)
            s["absrel"] += rel[v].sum(); s["sqrel"] += ((p - gt) ** 2 / np.maximum(gt, 1e-3))[v].sum()
            s["sq"] += ((p - gt) ** 2)[v].sum(); s["a1"] += (np.maximum(p / np.maximum(gt, 1e-3), gt / p) < 1.25)[v].sum()
            s["n"] += int(v.sum())
            allbox = np.zeros((H, W), bool)
            for cat, m, box in objects(d["frame"], W0, H0, gt):
                allbox |= box
                if cat is not None:
                    per_obj.append(float(rel[m].mean())); cats.append(cat)
            for k, r in [("box", allbox), ("near<15", gt < 15), ("mid15-35", (gt >= 15) & (gt < 35)), ("far>35", gt >= 35)]:
                mm = v & r
                reg[k][0] += rel[mm].sum(); reg[k][1] += int(mm.sum())
    n = max(s["n"], 1)
    out = dict(AbsRel=s["absrel"] / n, SqRel=s["sqrel"] / n, RMSE=(s["sq"] / n) ** 0.5, d1=s["a1"] / n)
    out.update({k: reg[k][0] / max(reg[k][1], 1) for k in reg})
    return out, np.array(per_obj), np.array(cats)


def main():
    ds = KittiJointDataset(ROOT, load_split(os.environ.get("VAL_SPLIT", "val.txt")))
    res = {}
    for t in TAGS:
        for sd in ([0] if t == "zeroshot" else SEEDS):
            model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(DEV)
            if t != "zeroshot":
                p = f"models/da/{t}_s{sd}_last.pt"
                if not os.path.exists(p):
                    print(f"(missing {p} -- skipping)"); continue
                model.load_state_dict(torch.load(p, map_location=DEV))
            m, e, c = evaluate(model, ds)
            res[(t, sd)] = (m, e, c)
            print(f"{t:11s} s{sd} | " + " | ".join(f"{k} {v:.4f}" for k, v in m.items()) + " | "
                  + " | ".join(f"{k} {e[c == k].mean():.4f}" for k in CATS), flush=True)

    print("\n=== mean over seeds ===")
    keys = list(next(iter(res.values()))[0].keys())
    print(f"{'model':11s} | " + " | ".join(f"{k:8s}" for k in keys + CATS))
    for t in TAGS:
        rows = [res[(t, s)] for s in SEEDS if (t, s) in res]
        if rows:
            print(f"{t:11s} | " + " | ".join(f"{st.mean(r[0][k] for r in rows):8.4f}" for k in keys) + " | "
                  + " | ".join(f"{st.mean(float(r[1][r[2] == k].mean()) for r in rows):8.4f}" for k in CATS))

    print(f"\n=== paired vs {REF}: % objects improved | median change ===")
    for t in TAGS:
        pairs = [(res[(t, s)], res[(REF, s)]) for s in SEEDS if t != REF and (t, s) in res and (REF, s) in res]
        if not pairs:
            continue
        new = np.concatenate([a[1] for a, _ in pairs]); ref = np.concatenate([b[1] for _, b in pairs])
        cc = np.concatenate([a[2] for a, _ in pairs])
        print(f"{t:11s} ({len(pairs)} seeds) | " + " | ".join(
            f"{k} {100 * float((new[cc == k] < ref[cc == k]).mean()):4.1f}% "
            f"{100 * float(np.median((new[cc == k] - ref[cc == k]) / np.maximum(ref[cc == k], 1e-6))):+5.1f}%"
            for k in CATS))


if __name__ == "__main__":
    main()
