"""
Fusion v2 -- three modes in one file for a clean ablation:
    FUSION_MODE=none     baseline (shared trunk, forked heads, no exchange)
    FUSION_MODE=gate     your v1 soft bidirectional gating
    FUSION_MODE=inject   NEW: explicit bidirectional injection
                         (predicted coarse depth -> detection branch as a channel;
                          coarse objectness -> depth branch as a channel)

Only the fusion block differs between modes; the recipe (data, aug, losses, optimizer)
is imported from train_joint_v2, so any metric change is attributable to the mechanism.

Run all three (parallelise across your 2 GPUs in two waves):
    FUSION_MODE=none   python train_fusion2.py
    FUSION_MODE=gate   python train_fusion2.py
    FUSION_MODE=inject python train_fusion2.py
Saves {mode}_best_depth.pt and {mode}_best_det.pt.

Needs train_joint_v2.py, kitti_dataset.py, train.txt/val.txt.
"""
import contextlib
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path

from train_joint_v2 import (JointDataset, UpBlock, make_encoder, det_loss, masked_l1,
                            accumulate, MEAN, STD, DEVICE, IMG_H, IMG_W, STRIDE, NUM_CLS,
                            BATCH, EPOCHS, LR, WD, DEPTH_W, NUM_WORKERS)
from kitti_dataset import load_split

MODE = os.environ.get("FUSION_MODE", "inject")     # none | gate | inject
SEED = int(os.environ.get("SEED", "0"))            # change per run for the seed study
AUX_W = float(os.environ.get("AUX_W", "0.05"))     # coarse-depth aux weight (set 0 for ablation)
RUN_TAG = os.environ.get("RUN_TAG", MODE)          # checkpoint name tag (defaults to mode)
CKPT_DIR = Path(os.environ.get("CKPT_DIR", "models"))


class CrossTaskGate(nn.Module):
    def __init__(self, c=64):
        super().__init__()
        self.det_b = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(True))
        self.dep_b = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(True))
        self.det_gate = nn.Conv2d(c, c, 1)
        self.dep_gate = nn.Conv2d(c, c, 1)

    def forward(self, f):
        d, z = self.det_b(f), self.dep_b(f)
        return d * torch.sigmoid(self.det_gate(z)), z * torch.sigmoid(self.dep_gate(d))


class FusionNet(nn.Module):
    def __init__(self, mode="inject"):
        super().__init__()
        self.mode = mode
        e = make_encoder()
        self.stem = nn.Sequential(e.conv1, e.bn1, e.relu)
        self.maxpool = e.maxpool
        self.l1, self.l2, self.l3, self.l4 = e.layer1, e.layer2, e.layer3, e.layer4
        self.up4 = UpBlock(512, 256, 256)
        self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64, 64)
        self.up1 = UpBlock(64, 64, 32)

        if mode == "gate":
            self.gate = CrossTaskGate(64)
        if mode == "inject":
            self.depth_cue = nn.Conv2d(64, 1, 1)
            self.obj_cue = nn.Conv2d(64, 1, 1)
            self.det_mix = nn.Sequential(nn.Conv2d(65, 64, 3, padding=1),
                                         nn.BatchNorm2d(64), nn.ReLU(True))
            self.dep_mix = nn.Sequential(nn.Conv2d(65, 64, 3, padding=1),
                                         nn.BatchNorm2d(64), nn.ReLU(True))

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
        s = self.stem(x)
        x1 = self.l1(self.maxpool(s))
        x2 = self.l2(x1)
        x3 = self.l3(x2)
        x4 = self.l4(x3)
        f4 = self.up2(self.up3(self.up4(x4, x3), x2), x1)

        aux = None
        if self.mode == "none":
            f_det = f_dep = f4
        elif self.mode == "gate":
            f_det, f_dep = self.gate(f4)
        else:  # inject
            cd = F.softplus(self.depth_cue(f4))          # coarse depth, /4
            co = torch.sigmoid(self.obj_cue(f4))         # coarse objectness, /4
            f_det = self.det_mix(torch.cat([f4, cd], 1))  # detection sees depth
            f_dep = self.dep_mix(torch.cat([f4, co], 1))  # depth sees objectness
            aux = cd.squeeze(1)

        hm, wh, reg = torch.sigmoid(self.hm(f_det)), self.wh(f_det), self.reg(f_det)
        d = self.up1(f_dep, s)
        d = F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)
        depth = F.softplus(self.depth_out(d)).squeeze(1)
        return depth, hm, wh, reg, aux


def main():
    print(f"device {DEVICE} | mode: {MODE} | seed: {SEED} | aux_w: {AUX_W} | tag: {RUN_TAG}")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED); random.seed(SEED)
    tr = DataLoader(JointDataset(load_split("train.txt"), train=True), batch_size=BATCH,
                    shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    va = DataLoader(JointDataset(load_split("val.txt"), train=False), batch_size=BATCH,
                    shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = FusionNet(mode=MODE).to(DEVICE)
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
                pd, phm, pwh, preg, aux = model((img - MEAN) / STD)
                loss = det_loss(phm, hm, pwh, wh, preg, reg, m) + DEPTH_W * masked_l1(pd, depth, dm)
                if aux is not None:
                    dds = F.interpolate(depth[:, None], scale_factor=1.0 / STRIDE,
                                        mode="nearest")[:, 0]
                    loss = loss + AUX_W * masked_l1(aux, dds, dds > 0)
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
                    pd, phm, pwh, preg, _ = model((img - MEAN) / STD)
                accumulate(pd, depth, dm, acc)
                dl += det_loss(phm, hm, pwh, wh, preg, reg, m).item(); vb += 1
        n = max(acc["n"], 1)
        absrel, rmse, a1, det = acc["absrel"]/n, (acc["sq"]/n)**0.5, acc["a1"]/n, dl/vb
        print(f"ep {ep:2d} | train {run/nb:5.3f} | AbsRel {absrel:.3f} RMSE {rmse:4.2f} "
              f"d<1.25 {a1:.3f} | val det {det:.3f}")
        if absrel < best_dep:
            best_dep = absrel; torch.save(model.state_dict(), CKPT_DIR / f"{RUN_TAG}_s{SEED}_best_depth.pt")
        if det < best_det:
            best_det = det; torch.save(model.state_dict(), CKPT_DIR / f"{RUN_TAG}_s{SEED}_best_det.pt")

    torch.save(model.state_dict(), CKPT_DIR / f"{RUN_TAG}_s{SEED}_last.pt")   # consistent eval checkpoint
    print(f"done [{RUN_TAG} seed {SEED}]. best AbsRel {best_dep:.3f} | best det {best_det:.3f}")


if __name__ == "__main__":
    main()
