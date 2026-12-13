"""train_kitti_nov.py - paper 2 on KITTI (Mac / MPS). Same recipe as train_objdepth_unc.py (paper 1).

MODE=dmask  (A) depth-consistent object mask + uncertainty weighting [det, depth]; compare to objawareunc.
              Inside each GT box only LiDAR pixels within max(DM_MIN, DM_TAU*median) of the box's median
              depth get weight OBJ_W (occluders / background inside the box drop out).
MODE=runc   (B) region-wise uncertainty, no alpha: learned log-variances [det, object depth, bg depth],
              object region = full GT boxes.
MODE=both   (A + B) region-wise uncertainty with the depth-consistent object mask.
Env: SEED, RUN_TAG (nov_<MODE>), CKPT_DIR (models/objdepth), OBJ_W (5), DM_TAU (0.15), DM_MIN (1.5),
     NUM_WORKERS (6), EPOCHS (via train_joint_v2, default 20).
Saves {RUN_TAG}_s{SEED}_last.pt and _best.pt, so eval_joint_*.py can evaluate it next to the paper-1 models.
"""
import contextlib
import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    torch.multiprocessing.set_sharing_strategy("file_system")
except Exception:
    pass

from train_fusion2 import FusionNet
from train_joint_v2 import (build_targets, augment, det_loss, accumulate, MEAN, STD, DEVICE,
                            IMG_H, IMG_W, STRIDE, BATCH, EPOCHS, LR, WD)
from kitti_dataset import ROOT, KittiJointDataset, load_split

MODE = os.environ.get("MODE", "dmask")
assert MODE in ("dmask", "mad", "runc", "both"), f"unknown MODE {MODE}"
OBJ_W = float(os.environ.get("OBJ_W", "5.0"))
SEED = int(os.environ.get("SEED", "0"))
RUN_TAG = os.environ.get("RUN_TAG", f"nov_{MODE}")
CKPT_DIR = os.environ.get("CKPT_DIR", "models/objdepth")
os.makedirs(CKPT_DIR, exist_ok=True)
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "6"))
DM_TAU = float(os.environ.get("DM_TAU", "0.15"))
DM_MIN = float(os.environ.get("DM_MIN", "1.5"))
FALLBACK = os.environ.get("FALLBACK") == "1"   # boxes with < 4 LiDAR points keep the full box (far objects)
CONSISTENT = MODE in ("dmask", "mad", "both")
NLV = 2 if MODE in ("dmask", "mad") else 3


def object_mask(depth, boxes, consistent):
    """Bool HxW map of 'object' pixels: full boxes, or (consistent) only box pixels with valid depth within
    max(DM_MIN, DM_TAU*median) of that box's median depth. A pixel inside several boxes counts if it matches
    any of them, so an occluder is kept by its own box, not by the hidden object's box."""
    H, W = depth.shape
    om = torch.zeros(H, W, dtype=torch.bool)
    for x1, y1, x2, y2 in boxes:
        ys, ye = max(int(y1), 0), min(int(y2) + 1, H)
        xs, xe = max(int(x1), 0), min(int(x2) + 1, W)
        if ye <= ys or xe <= xs:
            continue
        if not consistent:
            om[ys:ye, xs:xe] = True
            continue
        d = depth[ys:ye, xs:xe]
        v = d > 0
        if v.sum() < 4:
            if FALLBACK:
                om[ys:ye, xs:xe] = True
            continue
        med = d[v].median()
        if MODE == "mad":   # robust-statistics variant: |d - median| <= 2.5 * 1.4826 * MAD
            band = 2.5 * (1.4826 * float((d[v] - med).abs().median()) + 1e-6)
        else:
            band = max(DM_MIN, DM_TAU * float(med))
        om[ys:ye, xs:xe] |= v & ((d - med).abs() <= band)
    return om


class NovDataset(Dataset):
    def __init__(self, ids, train=False):
        self.base = KittiJointDataset(ROOT, ids)
        self.train = train

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        s = self.base[i]
        _, H0, W0 = s["image"].shape
        img = F.interpolate(s["image"][None], (IMG_H, IMG_W), mode="bilinear", align_corners=False)[0]
        depth = F.interpolate(s["depth"][None, None], (IMG_H, IMG_W), mode="nearest")[0, 0]
        boxes = s["boxes"].numpy().copy()
        if len(boxes):
            boxes[:, [0, 2]] *= IMG_W / W0
            boxes[:, [1, 3]] *= IMG_H / H0
        if self.train:
            img, depth, boxes = augment(img, depth, boxes)
        om = object_mask(depth, boxes, CONSISTENT)
        fb = boxes.copy()
        if len(fb):
            fb[:, [0, 2]] /= STRIDE
            fb[:, [1, 3]] /= STRIDE
        hm, wh, reg, dmask = build_targets(fb, s["labels"].numpy(), IMG_H // STRIDE, IMG_W // STRIDE)
        return img, depth, depth > 0, om, hm, wh, reg, dmask


def masked_mean_l1(pred, gt, m):
    return (pred - gt).abs()[m].mean() if m.any() else pred.sum() * 0.0


def depth_terms(pd, depth, dm, om, s):
    pd, depth = pd.float(), depth.float()
    valid = dm & (depth > 0)
    if MODE in ("dmask", "mad"):
        w = (1.0 + (OBJ_W - 1.0) * om.float())[valid]
        lp = ((pd - depth).abs()[valid] * w).sum() / w.sum().clamp(min=1e-6)
        return torch.exp(-s[1]) * lp + s[1]
    mo, mb = valid & om, valid & ~om
    out = pd.sum() * 0.0
    if mo.any():
        out = out + torch.exp(-s[1]) * masked_mean_l1(pd, depth, mo) + s[1]
    if mb.any():
        out = out + torch.exp(-s[2]) * masked_mean_l1(pd, depth, mb) + s[2]
    return out


def main():
    print(f"device {DEVICE} | MODE {MODE} | seed {SEED} | tag {RUN_TAG} | tau {DM_TAU} min {DM_MIN}", flush=True)
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED); random.seed(SEED)

    tr = DataLoader(NovDataset(load_split("train.txt"), train=True), batch_size=BATCH,
                    shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    va = DataLoader(NovDataset(load_split("val.txt"), train=False), batch_size=BATCH,
                    shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = FusionNet(mode="none").to(DEVICE)
    logvars = torch.zeros(NLV, device=DEVICE, requires_grad=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    opt.add_param_group(dict(params=[logvars], lr=1e-2, weight_decay=0.0))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best = float("inf")
    start = 0
    resume = os.path.join(CKPT_DIR, f"{RUN_TAG}_s{SEED}_resume.pt")   # survives power cuts / crashes
    if os.path.exists(resume):
        st = torch.load(resume, map_location=DEVICE)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        logvars.data.copy_(st["logvars"].to(DEVICE))
        best, start = st["best"], st["epoch"] + 1
        print(f"resumed at epoch {start} (best so far {best:.3f})", flush=True)

    for ep in range(start, EPOCHS):
        model.train()
        run = 0.0; nb = 0; share = 0.0
        for img, depth, dm, om, hm, wh, reg, m in tr:
            img, depth, dm, om = img.to(DEVICE), depth.to(DEVICE), dm.to(DEVICE), om.to(DEVICE)
            hm, wh, reg, m = hm.to(DEVICE), wh.to(DEVICE), reg.to(DEVICE), m.to(DEVICE)
            opt.zero_grad()
            with contextlib.nullcontext():
                pd, phm, pwh, preg, _ = model((img - MEAN) / STD)
                ld = det_loss(phm, hm, pwh, wh, preg, reg, m)
            s = logvars.clamp(-4.0, 4.0)
            loss = torch.exp(-s[0]) * ld.float() + s[0] + depth_terms(pd, depth, dm, om, s)
            loss.backward(); opt.step()
            run += loss.item(); nb += 1
            v = dm & (depth > 0)
            share += ((om & v).sum() / v.sum().clamp(min=1)).item()
        sched.step()

        model.eval()
        acc = {"absrel": 0.0, "sq": 0.0, "a1": 0.0, "n": 0}
        with torch.no_grad():
            for img, depth, dm, om, hm, wh, reg, m in va:
                img, depth, dm = img.to(DEVICE), depth.to(DEVICE), dm.to(DEVICE)
                pd, _, _, _, _ = model((img - MEAN) / STD)
                accumulate(pd, depth, dm, acc)
        n = max(acc["n"], 1)
        absrel = acc["absrel"] / n
        lv = " ".join(f"{x:.2f}" for x in logvars.detach().cpu().tolist())
        print(f"ep {ep:2d} | train {run/nb:5.3f} | val AbsRel(overall) {absrel:.3f} | logvars {lv} "
              f"| obj share of LiDAR px {100*share/nb:.1f}%", flush=True)
        if absrel < best:
            best = absrel
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, f"{RUN_TAG}_s{SEED}_best.pt"))
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        logvars=logvars.detach().cpu(), best=best, epoch=ep), resume + ".tmp")
        os.replace(resume + ".tmp", resume)

    torch.save(model.state_dict(), os.path.join(CKPT_DIR, f"{RUN_TAG}_s{SEED}_last.pt"))
    if os.path.exists(resume):
        os.remove(resume)
    print(f"done [{RUN_TAG} s{SEED}]. best overall AbsRel {best:.3f}", flush=True)


if __name__ == "__main__":
    main()
