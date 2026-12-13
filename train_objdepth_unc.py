"""
Object-aware depth supervision (architecture fixed = baseline shared backbone).

Question: does weighting the depth loss MORE inside object boxes improve depth where
it matters (on/near objects) vs. uniform sparse supervision?

Same code, two settings:
    OBJ_W=1  -> uniform baseline (weights all valid pixels equally)
    OBJ_W=5  -> object-aware (pixels inside GT boxes weighted 5x)

Run both across seeds (parallelise on your 2 GPUs):
    for s in 0 1 2; do
      CUDA_VISIBLE_DEVICES=0 OBJ_W=1 RUN_TAG=uniform  SEED=$s python train_objdepth.py &
      CUDA_VISIBLE_DEVICES=1 OBJ_W=5 RUN_TAG=objaware SEED=$s python train_objdepth.py &
      wait
    done

Saves {tag}_s{seed}_last.pt and {tag}_s{seed}_best.pt.
Needs train_fusion2.py, train_joint_v2.py, kitti_dataset.py, train.txt/val.txt.
"""
import contextlib
import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Avoid file-descriptor / shared-memory exhaustion when running parallel jobs + many workers
try:
    torch.multiprocessing.set_sharing_strategy("file_system")
except Exception:
    pass

from train_fusion2 import FusionNet
from train_joint_v2 import (build_targets, augment, det_loss, accumulate, MEAN, STD, DEVICE,
                            IMG_H, IMG_W, STRIDE, BATCH, EPOCHS, LR, WD, DEPTH_W, NUM_WORKERS)
from kitti_dataset import ROOT, KittiJointDataset, load_split

OBJ_W = float(os.environ.get("OBJ_W", "5.0"))      # depth-loss weight inside boxes (1.0 = uniform)
SEED = int(os.environ.get("SEED", "0"))
RUN_TAG = os.environ.get("RUN_TAG", "objaware" if OBJ_W != 1.0 else "uniform")
CKPT_DIR = os.environ.get("CKPT_DIR", "models/objdepth")   # checkpoints go here (auto-created)
os.makedirs(CKPT_DIR, exist_ok=True)
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "6"))      # lower this if you hit dataloader errors


def build_weight_map(boxes, H, W):
    wmap = np.ones((H, W), np.float32)
    for x1, y1, x2, y2 in boxes:
        a, b, c, d = int(max(0, x1)), int(max(0, y1)), int(min(W, x2)), int(min(H, y2))
        if c > a and d > b:
            wmap[b:d, a:c] = OBJ_W
    return wmap


class ObjDepthDataset(Dataset):
    def __init__(self, ids, train=False):
        self.base = KittiJointDataset(ROOT, ids)
        self.train = train

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        s = self.base[i]
        _, H0, W0 = s["image"].shape
        img = F.interpolate(s["image"][None], (IMG_H, IMG_W),
                            mode="bilinear", align_corners=False)[0]
        depth = F.interpolate(s["depth"][None, None], (IMG_H, IMG_W), mode="nearest")[0, 0]
        boxes = s["boxes"].numpy().copy()
        if len(boxes):
            boxes[:, [0, 2]] *= IMG_W / W0
            boxes[:, [1, 3]] *= IMG_H / H0
        if self.train:
            img, depth, boxes = augment(img, depth, boxes)
        wmap = torch.from_numpy(build_weight_map(boxes, IMG_H, IMG_W))
        fb = boxes.copy()
        if len(fb):
            fb[:, [0, 2]] /= STRIDE
            fb[:, [1, 3]] /= STRIDE
        hm, wh, reg, dmask = build_targets(fb, s["labels"].numpy(), IMG_H // STRIDE, IMG_W // STRIDE)
        return img, depth, depth > 0, wmap, hm, wh, reg, dmask


def weighted_masked_l1(pred, gt, mask, wmap):
    w = wmap * (mask & (gt > 0)).float()
    denom = w.sum()
    if denom == 0:
        return pred.sum() * 0.0
    return (w * (pred - gt).abs()).sum() / denom


def main():
    print(f"device {DEVICE} | OBJ_W {OBJ_W} | seed {SEED} | tag {RUN_TAG}")
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED); random.seed(SEED)

    tr = DataLoader(ObjDepthDataset(load_split("train.txt"), train=True), batch_size=BATCH,
                    shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    va = DataLoader(ObjDepthDataset(load_split("val.txt"), train=False), batch_size=BATCH,
                    shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = FusionNet(mode="none").to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    UNC = os.environ.get('UNC') == '1'          # uncertainty weighting (Kendall et al.), as in run_vk.py
    logvars = torch.zeros(2, device=DEVICE, requires_grad=True)   # [det, depth]
    if UNC:
        opt.add_param_group(dict(params=[logvars], lr=1e-2, weight_decay=0.0))
    print(f'OBJ_W={OBJ_W} UNC={UNC} tag={RUN_TAG} seed={SEED}', flush=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    best = float("inf")
    start = 0
    resume = os.path.join(CKPT_DIR, f"{RUN_TAG}_s{SEED}_resume.pt")   # survives reboots / crashes
    if os.path.exists(resume):
        st = torch.load(resume, map_location=DEVICE)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        logvars.data.copy_(st["logvars"].to(DEVICE))
        best, start = st["best"], st["epoch"] + 1
        print(f"resumed at epoch {start} (best so far {best:.3f})", flush=True)

    for ep in range(start, EPOCHS):
        model.train()
        run = 0.0; nb = 0
        for img, depth, dm, wmap, hm, wh, reg, m in tr:
            img, depth, dm, wmap = img.to(DEVICE), depth.to(DEVICE), dm.to(DEVICE), wmap.to(DEVICE)
            hm, wh, reg, m = hm.to(DEVICE), wh.to(DEVICE), reg.to(DEVICE), m.to(DEVICE)
            opt.zero_grad()
            with contextlib.nullcontext():
                pd, phm, pwh, preg, _ = model((img - MEAN) / STD)
                ld = det_loss(phm, hm, pwh, wh, preg, reg, m)
                lp = weighted_masked_l1(pd, depth, dm, wmap)
                if UNC:
                    sv = logvars.clamp(-4.0, 4.0)
                    loss = torch.exp(-sv[0]) * ld + sv[0] + torch.exp(-sv[1]) * lp + sv[1]
                else:
                    loss = ld + DEPTH_W * lp
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += loss.item(); nb += 1
        sched.step()

        model.eval()
        acc = {"absrel": 0.0, "sq": 0.0, "a1": 0.0, "n": 0}
        with torch.no_grad():
            for img, depth, dm, wmap, hm, wh, reg, m in va:
                img, depth, dm = img.to(DEVICE), depth.to(DEVICE), dm.to(DEVICE)
                with contextlib.nullcontext():
                    pd, _, _, _, _ = model((img - MEAN) / STD)
                accumulate(pd, depth, dm, acc)
        n = max(acc["n"], 1)
        absrel = acc["absrel"] / n
        print(f"ep {ep:2d} | train {run/nb:5.3f} | val AbsRel(overall) {absrel:.3f} | logvar {logvars[0].item():.2f} {logvars[1].item():.2f}", flush=True)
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