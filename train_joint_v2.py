"""
JOINT detection + depth baseline -- v2 with augmentation + regularization.

Fixes the detection overfitting seen in v1 (train loss down, val det loss up):
  * data augmentation: random horizontal flip (image + depth + boxes, kept consistent)
    and brightness/contrast jitter -- TRAIN ONLY
  * AdamW weight decay
  * saves best-DEPTH and best-DETECTION checkpoints separately

Use the SAME recipe later for the fusion model so the comparison is fair.

Needs kitti_dataset.py + train.txt/val.txt.
Run:  python train_joint_v2.py
Deps: pip install torch torchvision numpy
"""
import contextlib
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vkitti"))
DATASET = os.environ.get("DATASET", "kitti")
if DATASET == "vkitti2":
    from vkitti.vkitti_joint import VKittiJointDataset
    VROOT = os.environ.get("VKITTI_ROOT", "data/vkitti2")
    CLASSES = ["Car", "Van"]
    TRAIN_SCENES = ["Scene01", "Scene02", "Scene18", "Scene20"]
    VAL_SCENES = ["Scene06"]
else:
    from kitti_dataset import ROOT, KittiJointDataset, load_split, CLASSES

# ----------------------------- CONFIG ---------------------------------
IMG_H, IMG_W = 256, 832
STRIDE   = 4
NUM_CLS  = len(CLASSES)
BATCH    = 12
EPOCHS   = int(os.environ.get("EPOCHS", 20))
LR       = 1e-4
WD       = 1e-2
DEPTH_W  = 0.1
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 10))
MAX_DEPTH = 80.0
DEVICE   = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
CKPT_DIR = Path("models") / ("vkitti2" if DATASET == "vkitti2" else "")
# -----------------------------------------------------------------------

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(DEVICE)
STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(DEVICE)


def gaussian_radius(det_size, min_overlap=0.7):
    h, w = det_size
    b1, c1 = h + w, w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 - math.sqrt(max(b1 * b1 - 4 * c1, 0))) / 2
    b2, c2 = 2 * (h + w), (1 - min_overlap) * w * h
    r2 = (b2 - math.sqrt(max(b2 * b2 - 16 * c2, 0))) / 8
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(max(b3 * b3 - 4 * a3 * c3, 0))) / (2 * a3)
    return max(0, int(min(r1, r2, r3)))


def draw_gaussian(hm, cx, cy, radius):
    sigma = (2 * radius + 1) / 6
    ax = np.arange(-radius, radius + 1)
    g = np.exp(-(ax[None] ** 2 + ax[:, None] ** 2) / (2 * sigma * sigma))
    H, W = hm.shape
    l, r = min(cx, radius), min(W - cx, radius + 1)
    t, b = min(cy, radius), min(H - cy, radius + 1)
    if min(r + l, b + t) > 0:
        np.maximum(hm[cy - t:cy + b, cx - l:cx + r],
                   g[radius - t:radius + b, radius - l:radius + r],
                   out=hm[cy - t:cy + b, cx - l:cx + r])


def build_targets(boxes, labels, Hf, Wf):
    hm = np.zeros((NUM_CLS, Hf, Wf), np.float32)
    wh = np.zeros((2, Hf, Wf), np.float32)
    reg = np.zeros((2, Hf, Wf), np.float32)
    mask = np.zeros((1, Hf, Wf), np.float32)
    for (x1, y1, x2, y2), cls in zip(boxes, labels):
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        cxf, cyf = (x1 + x2) / 2, (y1 + y2) / 2
        cx, cy = int(cxf), int(cyf)
        if not (0 <= cx < Wf and 0 <= cy < Hf):
            continue
        draw_gaussian(hm[cls], cx, cy, gaussian_radius((h, w)))
        wh[:, cy, cx] = [w, h]
        reg[:, cy, cx] = [cxf - cx, cyf - cy]
        mask[0, cy, cx] = 1
    return (torch.from_numpy(hm), torch.from_numpy(wh),
            torch.from_numpy(reg), torch.from_numpy(mask))


def focal_loss(pred, gt):
    pred = pred.clamp(1e-6, 1 - 1e-6)
    pos, neg = gt.eq(1).float(), gt.lt(1).float()
    neg_w = torch.pow(1 - gt, 4)
    pos_l = (torch.log(pred) * torch.pow(1 - pred, 2) * pos).sum()
    neg_l = (torch.log(1 - pred) * torch.pow(pred, 2) * neg_w * neg).sum()
    n = pos.sum()
    return -neg_l if n == 0 else -(pos_l + neg_l) / n


def reg_l1(pred, target, mask):
    m = mask.expand_as(pred)
    return F.l1_loss(pred * m, target * m, reduction="sum") / (mask.sum() + 1e-4)


def masked_l1(pred, gt, mask):
    m = mask & (gt > 0)
    return (pred[m] - gt[m]).abs().mean() if m.any() else pred.sum() * 0.0


def augment(img, depth, boxes):
    if random.random() < 0.5:                       # horizontal flip
        img = torch.flip(img, dims=[2])
        depth = torch.flip(depth, dims=[1])
        if len(boxes):
            x1, x2 = boxes[:, 0].copy(), boxes[:, 2].copy()
            boxes[:, 0] = IMG_W - x2
            boxes[:, 2] = IMG_W - x1
    if random.random() < 0.5:                       # brightness
        img = (img * random.uniform(0.7, 1.3)).clamp(0, 1)
    if random.random() < 0.5:                       # contrast
        mu = img.mean()
        img = ((img - mu) * random.uniform(0.7, 1.3) + mu).clamp(0, 1)
    return img, depth, boxes


class JointDataset(Dataset):
    def __init__(self, ids, train=False):
        self.base = VKittiJointDataset(VROOT, ids) if DATASET == "vkitti2" else KittiJointDataset(ROOT, ids)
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
        if len(boxes):                              # to input (IMG) resolution
            boxes[:, [0, 2]] *= IMG_W / W0
            boxes[:, [1, 3]] *= IMG_H / H0
        if self.train:
            img, depth, boxes = augment(img, depth, boxes)
        fb = boxes.copy()
        if len(fb):                                 # input res -> feature res
            fb[:, [0, 2]] /= STRIDE
            fb[:, [1, 3]] /= STRIDE
        hm, wh, reg, dmask = build_targets(fb, s["labels"].numpy(),
                                           IMG_H // STRIDE, IMG_W // STRIDE)
        return img, depth, depth > 0, hm, wh, reg, dmask


import os as _os
ENCODER = _os.environ.get("ENCODER", "resnet18")      # resnet18 (default) | resnet50
ENC_CH = (256, 512, 1024, 2048) if ENCODER == "resnet50" else (64, 128, 256, 512)


def make_encoder():
    if ENCODER == "resnet50":     # no silent fallback: random weights would invalidate the comparison
        return torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.DEFAULT)
    try:
        return torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
    except Exception:
        return torchvision.models.resnet18(weights=None)


class UpBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
            nn.Conv2d(cout, cout, 3, padding=1),        nn.BatchNorm2d(cout), nn.ReLU(True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class JointNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.timm_enc = None
        if ENCODER.startswith("timm:"):           # any timm backbone with stride-2..32 features
            import timm
            name = ENCODER[5:]
            probe = timm.create_model(name, pretrained=False, features_only=True)
            red = list(probe.feature_info.reduction())
            idx = tuple(red.index(r) for r in (2, 4, 8, 16, 32))   # fails loudly if a stride is missing
            del probe
            # pretrained=True: no silent fallback to random weights
            self.timm_enc = timm.create_model(name, pretrained=True, features_only=True, out_indices=idx)
            c0, c1, c2, c3, c4 = self.timm_enc.feature_info.channels()
        else:
            e = make_encoder()
            self.stem = nn.Sequential(e.conv1, e.bn1, e.relu)
            self.maxpool = e.maxpool
            self.l1, self.l2, self.l3, self.l4 = e.layer1, e.layer2, e.layer3, e.layer4
            c0, (c1, c2, c3, c4) = 64, ENC_CH
        self.up4 = UpBlock(c4, c3, 256)
        self.up3 = UpBlock(256, c2, 128)
        self.up2 = UpBlock(128, c1, 64)
        self.up1 = UpBlock(64, c0, 32)

        def head(cout, bias=0.0):
            m = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(True),
                              nn.Conv2d(64, cout, 1))
            m[-1].bias.data.fill_(bias)
            return m
        self.hm = head(NUM_CLS, bias=-2.19)
        self.wh = head(2)
        self.reg = head(2)
        self.depth_out = nn.Conv2d(32, 1, 3, padding=1)

    def forward(self, x):
        H, W = x.shape[-2:]
        if self.timm_enc is not None:
            s, x1, x2, x3, x4 = self.timm_enc(x)
        else:
            s = self.stem(x)
            x1 = self.l1(self.maxpool(s))
            x2 = self.l2(x1)
            x3 = self.l3(x2)
            x4 = self.l4(x3)
        f4 = self.up2(self.up3(self.up4(x4, x3), x2), x1)
        hm, wh, reg = torch.sigmoid(self.hm(f4)), self.wh(f4), self.reg(f4)
        d = self.up1(f4, s)
        d = F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)
        depth = F.softplus(self.depth_out(d)).squeeze(1)
        return depth, hm, wh, reg


@torch.no_grad()
def accumulate(pred, gt, mask, acc):
    m = mask & (gt > 1e-3) & (gt < MAX_DEPTH)
    if not m.any():
        return
    p = pred[m].clamp(1e-3, MAX_DEPTH).float()
    g = gt[m].float()
    acc["absrel"] += (torch.abs(p - g) / g).sum().item()
    acc["sq"] += ((p - g) ** 2).sum().item()
    acc["a1"] += (torch.max(p / g, g / p) < 1.25).sum().item()
    acc["n"] += g.numel()


def det_loss(phm, hm, pwh, wh, preg, reg, m):
    return focal_loss(phm, hm) + 0.1 * reg_l1(pwh, wh, m) + reg_l1(preg, reg, m)


def main():
    print(f"device: {DEVICE} | depth_w={DEPTH_W} | wd={WD} | augment=on")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if DATASET == "vkitti2":
        tr_ds = JointDataset(TRAIN_SCENES, train=True)
        # draw 5947 samples per epoch = same steps per epoch as your KITTI recipe
        sampler = torch.utils.data.RandomSampler(tr_ds, replacement=True, num_samples=5947)
        tr = DataLoader(tr_ds, batch_size=BATCH, sampler=sampler, num_workers=NUM_WORKERS,
                        pin_memory=True, drop_last=True)
        va = DataLoader(JointDataset(VAL_SCENES, train=False), batch_size=BATCH,
                        shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    else:
        tr = DataLoader(JointDataset(load_split("train.txt"), train=True), batch_size=BATCH,
                        shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
        va = DataLoader(JointDataset(load_split("val.txt"), train=False), batch_size=BATCH,
                        shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = JointNet().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    best_dep, best_det = float("inf"), float("inf")

    for ep in range(EPOCHS):
        model.train()
        run = 0.0; nb = 0
        for img, depth, dm, hm, wh, reg, m in tr:
            img, depth, dm = img.to(DEVICE), depth.to(DEVICE), dm.to(DEVICE)
            hm, wh, reg, m = hm.to(DEVICE), wh.to(DEVICE), reg.to(DEVICE), m.to(DEVICE)
            opt.zero_grad()
            with contextlib.nullcontext():
                pd, phm, pwh, preg = model((img - MEAN) / STD)
                loss = det_loss(phm, hm, pwh, wh, preg, reg, m) + DEPTH_W * masked_l1(pd, depth, dm)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += loss.item(); nb += 1
        sched.step()

        model.eval()
        acc = {"absrel": 0.0, "sq": 0.0, "a1": 0.0, "n": 0}
        dl = 0.0; vb = 0
        with torch.no_grad():
            for img, depth, dm, hm, wh, reg, m in va:
                img, depth, dm = img.to(DEVICE), depth.to(DEVICE), dm.to(DEVICE)
                hm, wh, reg, m = hm.to(DEVICE), wh.to(DEVICE), reg.to(DEVICE), m.to(DEVICE)
                with contextlib.nullcontext():
                    pd, phm, pwh, preg = model((img - MEAN) / STD)
                accumulate(pd, depth, dm, acc)
                dl += det_loss(phm, hm, pwh, wh, preg, reg, m).item(); vb += 1
        n = max(acc["n"], 1)
        absrel, rmse, a1 = acc["absrel"] / n, (acc["sq"] / n) ** 0.5, acc["a1"] / n
        det = dl / vb
        print(f"ep {ep:2d} | train {run/nb:5.3f} | val AbsRel {absrel:.3f} RMSE {rmse:4.2f} "
              f"d<1.25 {a1:.3f} | val det {det:.3f}")
        if absrel < best_dep:
            best_dep = absrel; torch.save(model.state_dict(), CKPT_DIR / "joint_best_depth.pt")
        if det < best_det:
            best_det = det; torch.save(model.state_dict(), CKPT_DIR / "joint_best_det.pt")

    print(f"done. best val AbsRel {best_dep:.3f} | best val det loss {best_det:.3f}")


if __name__ == "__main__":
    main()
