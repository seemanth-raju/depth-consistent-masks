"""run_vk_nov.py - paper 2: occlusion-aware, hyperparameter-free object depth supervision (VKITTI2).

Same recipe as run_vk.py (paper 1). New env var MODE picks the method:
  MODE=dmask  (A) depth-consistent object mask: inside each GT box, only pixels whose GT depth is close
              to the box's median depth get weight OBJ_W (occluders and background inside the box drop out).
              Uses uncertainty weighting [det, depth] like paper 1's best (obj5 + UNC). Compare to obj5unc.
  MODE=runc   (B) region-wise uncertainty, no alpha: three learned log-variances [det, object depth,
              background depth]; object region = full GT boxes.
  MODE=both   (A + B) region-wise uncertainty with the depth-consistent object mask.
Other env vars: SEED (0), TAG (nov_<MODE>), EPOCHS (20), RESUME (1 = resume), OBJ_W (5, dmask only),
  DM_TAU (0.15) and DM_MIN (1.5 m): a box pixel counts as "object" if |d - median| <= max(DM_MIN, DM_TAU*median).
Saves models/vkitti2/final_<TAG>_s<SEED>.pt, so eval_vk.py works on it unchanged.
"""
import os
import random
os.environ["DATASET"] = "vkitti2"
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader
import train_joint_v2 as t
torch.multiprocessing.set_sharing_strategy("file_system")

MODE = os.environ.get("MODE", "dmask")
assert MODE in ("dmask", "runc", "both"), f"unknown MODE {MODE}"
SEED = int(os.environ.get("SEED", 0))
OBJ_W = float(os.environ.get("OBJ_W", 5))
TAG = os.environ.get("TAG", f"nov_{MODE}")
EPOCHS = int(os.environ.get("EPOCHS", 20))
RESUME = os.environ.get("RESUME") == "1"
DM_TAU = float(os.environ.get("DM_TAU", 0.15))
DM_MIN = float(os.environ.get("DM_MIN", 1.5))
CONSISTENT = MODE in ("dmask", "both")
NLV = 2 if MODE == "dmask" else 3          # log-variances: [det, depth] or [det, obj depth, bg depth]
UNC_LR = 1e-2
OUT = Path("models/vkitti2")
SAMPLES_PER_EPOCH = 5947


def object_mask(depth, boxes, consistent):
    """Bool HxW map of 'object' pixels. Full boxes, or (consistent) only box pixels whose GT depth lies
    within max(DM_MIN, DM_TAU*median) of that box's median valid depth. A pixel inside several boxes is
    an object pixel if it matches any of them, so an occluder is kept by its own box, not the hidden one."""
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
            continue
        med = d[v].median()
        band = max(DM_MIN, DM_TAU * float(med))
        om[ys:ye, xs:xe] |= v & ((d - med).abs() <= band)
    return om


class NDataset(t.JointDataset):
    def __getitem__(self, i):
        s = self.base[i]
        _, H0, W0 = s["image"].shape
        img = F.interpolate(s["image"][None], (t.IMG_H, t.IMG_W), mode="bilinear", align_corners=False)[0]
        depth = F.interpolate(s["depth"][None, None], (t.IMG_H, t.IMG_W), mode="nearest")[0, 0]
        boxes = s["boxes"].numpy().copy()
        if len(boxes):
            boxes[:, [0, 2]] *= t.IMG_W / W0
            boxes[:, [1, 3]] *= t.IMG_H / H0
        if self.train:
            img, depth, boxes = t.augment(img, depth, boxes)
        om = object_mask(depth, boxes, CONSISTENT)
        fb = boxes.copy()
        if len(fb):
            fb[:, [0, 2]] /= t.STRIDE
            fb[:, [1, 3]] /= t.STRIDE
        hm, wh, reg, dmask = t.build_targets(fb, s["labels"].numpy(),
                                             t.IMG_H // t.STRIDE, t.IMG_W // t.STRIDE)
        return img, depth, depth > 0, hm, wh, reg, dmask, om


def masked_mean_l1(pred, gt, m):
    return (pred - gt).abs()[m].mean() if m.any() else pred.sum() * 0.0


def depth_terms(pd, depth, dm, om, s):
    """Returns (loss contribution, object-pixel share) for the depth part."""
    pd, depth = pd.float(), depth.float()
    valid = dm & (depth > 0)
    if MODE == "dmask":
        w = 1.0 + (OBJ_W - 1.0) * om.float()
        ww = w[valid]
        lp = ((pd - depth).abs()[valid] * ww).sum() / ww.sum().clamp(min=1e-6)
        return torch.exp(-s[1]) * lp + s[1]
    mo, mb = valid & om, valid & ~om
    out = pd.sum() * 0.0
    if mo.any():
        out = out + torch.exp(-s[1]) * masked_mean_l1(pd, depth, mo) + s[1]
    if mb.any():
        out = out + torch.exp(-s[2]) * masked_mean_l1(pd, depth, mb) + s[2]
    return out


def main():
    random.seed(SEED); np.random.seed(SEED)
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    dev = t.DEVICE
    tr_ds = NDataset(t.TRAIN_SCENES, train=True)
    sampler = torch.utils.data.RandomSampler(tr_ds, replacement=True, num_samples=SAMPLES_PER_EPOCH)
    tr = DataLoader(tr_ds, batch_size=t.BATCH, sampler=sampler, num_workers=t.NUM_WORKERS,
                    pin_memory=True, drop_last=True)
    va = DataLoader(NDataset(t.VAL_SCENES, train=False), batch_size=t.BATCH, shuffle=False,
                    num_workers=t.NUM_WORKERS, pin_memory=True)

    model = t.JointNet().to(dev)
    logvars = torch.zeros(NLV, device=dev, requires_grad=True)
    opt = torch.optim.AdamW([dict(params=list(model.parameters())),
                             dict(params=[logvars], lr=UNC_LR, weight_decay=0.0)], lr=t.LR, weight_decay=t.WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler()

    last = OUT / f"last_{TAG}_s{SEED}.pt"
    start = 0
    if RESUME and last.exists():
        st = torch.load(last, map_location=dev)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        logvars.data.copy_(st["logvars"].to(dev))
        start = st["epoch"] + 1
        print(f"resumed at epoch {start}", flush=True)
    print(f"MODE={MODE} tag={TAG} seed={SEED} OBJ_W={OBJ_W} tau={DM_TAU} min={DM_MIN} epochs={EPOCHS}", flush=True)

    for ep in range(start, EPOCHS):
        model.train()
        run = 0.0; nb = 0; share = 0.0
        for img, depth, dm, hm, wh, reg, m, om in tr:
            img, depth, dm, om = (x.to(dev) for x in (img, depth, dm, om))
            hm, wh, reg, m = (x.to(dev) for x in (hm, wh, reg, m))
            opt.zero_grad()
            with torch.cuda.amp.autocast():
                pd, phm, pwh, preg = model((img - t.MEAN) / t.STD)
                ld = t.det_loss(phm, hm, pwh, wh, preg, reg, m)
            s = logvars.clamp(-4.0, 4.0)
            loss = torch.exp(-s[0]) * ld.float() + s[0] + depth_terms(pd, depth, dm, om, s)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += loss.item(); nb += 1
            share += om.float().mean().item()
        sched.step()

        model.eval()
        acc = {"absrel": 0.0, "sq": 0.0, "a1": 0.0, "n": 0}
        dl = 0.0; vb = 0
        with torch.no_grad():
            for img, depth, dm, hm, wh, reg, m, om in va:
                img, depth, dm = (x.to(dev) for x in (img, depth, dm))
                hm, wh, reg, m = (x.to(dev) for x in (hm, wh, reg, m))
                with torch.cuda.amp.autocast():
                    pd, phm, pwh, preg = model((img - t.MEAN) / t.STD)
                t.accumulate(pd, depth, dm, acc)
                dl += t.det_loss(phm, hm, pwh, wh, preg, reg, m).item(); vb += 1
        n = max(acc["n"], 1)
        lv = " ".join(f"{v:.2f}" for v in logvars.detach().cpu().tolist())
        print(f"ep {ep:2d} | train {run / nb:5.3f} | val AbsRel {acc['absrel'] / n:.3f} "
              f"RMSE {(acc['sq'] / n) ** 0.5:4.2f} d<1.25 {acc['a1'] / n:.3f} | val det {dl / vb:.3f} "
              f"| logvars {lv} | obj px {100 * share / nb:.1f}%", flush=True)
        ck = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                  scaler=scaler.state_dict(), epoch=ep, logvars=logvars.detach().cpu())
        torch.save(ck, last.with_suffix(".tmp"))
        os.replace(last.with_suffix(".tmp"), last)

    torch.save(model.state_dict(), OUT / f"final_{TAG}_s{SEED}.pt")
    print("done.", flush=True)


if __name__ == "__main__":
    main()
