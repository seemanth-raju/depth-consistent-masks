"""
Detection-parity check for the object-aware depth study.

Confirms the key control: does weighting depth toward objects hurt detection?
Computes detection mAP (overall / @.50 / @.75) for uniform vs objaware across
seeds, using the SAME CenterNet decode + COCO backend as your other evaluators,
so numbers are directly comparable.

Run:  python eval_objdepth_det.py
Deps: pip install torchmetrics pycocotools
Reads: models/objdepth/{uniform,objaware}_s{0,1,2}_last.pt
"""
import contextlib
import os
import statistics as st
import torch
import torch.nn.functional as F
from torchmetrics.detection import MeanAveragePrecision

from train_fusion2 import FusionNet
from train_joint_v2 import MEAN, STD, DEVICE, IMG_H, IMG_W, STRIDE
from kitti_dataset import ROOT, KittiJointDataset, load_split

TAGS = os.environ.get("TAGS", "uniform,objaware,objawareunc").split(",")
SEEDS = [0, 1, 2]
CKPT_DIR = "models/objdepth"
CKPT = os.path.join(CKPT_DIR, "{tag}_s{seed}_last.pt")
TOPK = 100


def decode(hm, wh, reg, K=TOPK):
    B, C, H, W = hm.shape
    keep = (F.max_pool2d(hm, 3, 1, 1) == hm).float()
    hm = hm * keep
    scores, inds = hm.view(B, -1).topk(K, dim=1)
    cls = inds // (H * W)
    loc = inds % (H * W)
    ys, xs = (loc // W).float(), (loc % W).float()
    idx = loc.unsqueeze(1).expand(B, 2, K)
    o = torch.gather(reg.view(B, 2, -1), 2, idx)
    s = torch.gather(wh.view(B, 2, -1), 2, idx)
    cx, cy = xs + o[:, 0], ys + o[:, 1]
    ww, hh = s[:, 0], s[:, 1]
    boxes = torch.stack([cx - ww / 2, cy - hh / 2, cx + ww / 2, cy + hh / 2], -1) * STRIDE
    return boxes, scores, cls


def eval_one(path, ds):
    model = FusionNet(mode="none").to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    with torch.no_grad():
        for i in range(len(ds)):
            s = ds[i]
            _, H0, W0 = s["image"].shape
            img = F.interpolate(s["image"][None], (IMG_H, IMG_W),
                                mode="bilinear", align_corners=False).to(DEVICE)
            with contextlib.nullcontext():
                pd, phm, pwh, preg, _ = model((img - MEAN) / STD)
            boxes, scores, cls = decode(phm.float(), pwh.float(), preg.float())
            gtb = s["boxes"].clone()
            if len(gtb):
                gtb[:, [0, 2]] *= IMG_W / W0
                gtb[:, [1, 3]] *= IMG_H / H0
            metric.update(
                [{"boxes": boxes[0].cpu(), "scores": scores[0].cpu(), "labels": cls[0].cpu()}],
                [{"boxes": gtb, "labels": s["labels"]}])
    d = metric.compute()
    return d["map"].item(), d["map_50"].item(), d["map_75"].item()


def main():
    ds = KittiJointDataset(ROOT, load_split(os.environ.get("VAL_SPLIT", "val.txt")))
    res = {t: {"map": [], "map50": [], "map75": []} for t in TAGS}
    for t in TAGS:
        for sd in SEEDS:
            path = CKPT.format(tag=t, seed=sd)
            try:
                m, m50, m75 = eval_one(path, ds)
            except FileNotFoundError:
                print(f"(missing {path} -- skipping)")
                continue
            res[t]["map"].append(m); res[t]["map50"].append(m50); res[t]["map75"].append(m75)
            print(f"{t:9s} s{sd} | mAP {m:.3f} | mAP@.50 {m50:.3f} | mAP@.75 {m75:.3f}")

    print("\n=== detection mAP (mean over seeds; higher is better) ===")
    print(f"{'model':9s} | mAP    | mAP@.50 | mAP@.75")
    for t in TAGS:
        if res[t]["map"]:
            print(f"{t:9s} | {st.mean(res[t]['map']):.3f}  | "
                  f"{st.mean(res[t]['map50']):.3f}   | {st.mean(res[t]['map75']):.3f}")


if __name__ == "__main__":
    main()