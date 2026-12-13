"""da_eval_vk.py - evaluate Depth Anything V2-Small runs on the Virtual KITTI 2 val scenes.

Per model: AbsRel, SqRel, RMSE, d<1.25 on all valid pixels (0 < d < 80 m), AbsRel inside the union of GT boxes
(object region), on the true vehicle pixels ("inst", instanceSegmentation PNGs), on a 2-px band around vehicle
outlines ("edge", where depth jumps from car to background), and by distance band; then means over seeds and Welch
p-values vs REF. Env: TAGS, REF, SEEDS (default 0,1,2).
Run: TAGS=da_uniform,da_box,da_dmask REF=da_box python da_eval_vk.py | tee da_eval_vk.txt
"""
import glob
import os
import statistics as st
import numpy as np
import cv2
import torch
from PIL import Image
import torch.nn.functional as F
from transformers import AutoModelForDepthEstimation
os.environ["DATASET"] = "vkitti2"
import train_joint_v2 as tj

MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
TAGS = os.environ.get("TAGS", "da_uniform,da_box,da_dmask").split(",")
REF = os.environ.get("REF", "da_box")
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2").split(",")]
H, W, MAX_D = 266, 868, 80.0
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
KEYS = ["AbsRel", "SqRel", "RMSE", "d1", "box", "inst", "edge", "near<15", "mid15-35", "far>35"]
_K3 = np.ones((3, 3), np.uint8)


def inst_regions(item):
    """(vehicle pixels, 2-px outline band) at (H, W) from the instance PNG, or (None, None) if it is missing."""
    c = glob.glob(os.path.join(tj.VROOT, item["scene"], item["var"], "frames", "instanceSegmentation",
                               "Camera_0", f"*_{item['frame']:05d}.png"))
    if not c:
        return None, None
    ins = np.array(Image.open(c[0]))
    if ins.ndim != 2:
        return None, None
    ins = cv2.resize(ins.astype(np.uint16), (W, H), interpolation=cv2.INTER_NEAREST)
    edge = cv2.dilate(ins, _K3, iterations=2) != cv2.erode(ins, _K3, iterations=2)
    return ins > 0, edge & (cv2.dilate((ins > 0).astype(np.uint8), _K3, iterations=2) > 0)


def evaluate(model, ds):
    model.eval()
    s = dict(absrel=0.0, sqrel=0.0, sq=0.0, a1=0.0, n=0)
    reg = {k: [0.0, 0] for k in KEYS[4:]}
    with torch.no_grad():
        for i in range(len(ds)):
            d = ds[i]
            _, H0, W0 = d["image"].shape
            img = F.interpolate(d["image"][None], (H, W), mode="bilinear", align_corners=False).to(DEV)
            gt = F.interpolate(d["depth"][None, None].float(), (H, W), mode="nearest")[0, 0].numpy()
            pd = model(pixel_values=(img - MEAN.to(DEV)) / STD.to(DEV)).predicted_depth
            if pd.shape[-2:] != (H, W):
                pd = F.interpolate(pd[:, None], (H, W), mode="bilinear", align_corners=False)[:, 0]
            p = np.clip(pd[0].float().cpu().numpy(), 1e-3, MAX_D)
            v = (gt > 1e-3) & (gt < MAX_D)
            g = np.maximum(gt, 1e-3)
            rel = np.abs(p - gt) / g
            s["absrel"] += rel[v].sum(); s["sqrel"] += ((p - gt) ** 2 / g)[v].sum()
            s["sq"] += ((p - gt) ** 2)[v].sum(); s["a1"] += (np.maximum(p / g, gt / p) < 1.25)[v].sum()
            s["n"] += int(v.sum())
            box = np.zeros((H, W), bool)
            for x1, y1, x2, y2 in d["boxes"].numpy():
                a, b = int(max(0, x1 * W / W0)), int(max(0, y1 * H / H0))
                c, e = int(min(W, x2 * W / W0)), int(min(H, y2 * H / H0))
                if c > a and e > b:
                    box[b:e, a:c] = True
            inst, edge = inst_regions(ds.items[i])
            for k, r in [("box", box), ("inst", inst), ("edge", edge), ("near<15", gt < 15), ("mid15-35", (gt >= 15) & (gt < 35)), ("far>35", gt >= 35)]:
                if r is None:
                    continue
                m = v & r
                reg[k][0] += rel[m].sum(); reg[k][1] += int(m.sum())
    n = max(s["n"], 1)
    out = dict(AbsRel=s["absrel"] / n, SqRel=s["sqrel"] / n, RMSE=(s["sq"] / n) ** 0.5, d1=s["a1"] / n)
    out.update({k: reg[k][0] / max(reg[k][1], 1) for k in reg})
    return out


def main():
    ds = tj.VKittiJointDataset(tj.VROOT, tj.VAL_SCENES)
    print(f"{len(ds)} val frames", flush=True)
    res = {}
    for t in TAGS:
        for sd in SEEDS:
            p = f"models/da_vk/{t}_s{sd}_last.pt"
            if not os.path.exists(p):
                print(f"(missing {p} -- skipping)"); continue
            model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(DEV)
            model.load_state_dict(torch.load(p, map_location=DEV))
            res[(t, sd)] = evaluate(model, ds)
            print(f"{t:11s} s{sd} | " + " | ".join(f"{k} {v:.4f}" for k, v in res[(t, sd)].items()), flush=True)
    print("\n=== mean over seeds (and Welch p vs %s) ===" % REF)
    try:
        from scipy import stats
    except Exception:
        stats = None
    for t in TAGS:
        rows = [res[(t, s)] for s in SEEDS if (t, s) in res]
        if not rows:
            continue
        line = f"{t:11s} | " + " | ".join(f"{k} {st.mean(r[k] for r in rows):.4f}" for k in KEYS)
        refs = [res[(REF, s)] for s in SEEDS if (REF, s) in res]
        if stats and t != REF and len(rows) >= 2 and len(refs) >= 2:
            line += "\n" + " " * 11 + " | p: " + " | ".join(
                f"{k} {stats.ttest_ind([r[k] for r in rows], [r[k] for r in refs], equal_var=False).pvalue:.3g}" for k in KEYS)
        print(line)


if __name__ == "__main__":
    main()
