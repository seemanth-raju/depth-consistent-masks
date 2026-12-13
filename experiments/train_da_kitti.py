"""train_da_kitti.py - Q1 step 1: is the depth-consistent object mask a plug-in gain for a STRONG pretrained
depth model? Fine-tunes Depth Anything V2-Small (metric, outdoor) on our KITTI split, depth only.

LOSS=uniform   plain masked L1 on LiDAR pixels (the standard fine-tuning baseline)
LOSS=box       pixels inside GT 2D boxes weighted OBJ_W (paper-1 style / box-based object supervision)
LOSS=dmask     only box pixels within max(DM_MIN, DM_TAU*median) of the box's median depth weighted OBJ_W (ours)
LOSS=mad       only box pixels with |d - median| <= 2.5 * 1.4826 * MAD weighted OBJ_W (robust-statistics variant)
Env: SEED (0), EPOCHS (10), OBJ_W (5), DM_TAU (0.15), DM_MIN (1.5), NUM_WORKERS (6), TAG (da_<LOSS>)
Saves models/da/<TAG>_s<SEED>_last.pt ; auto-resumes from models/da/<TAG>_s<SEED>_resume.pt
"""
import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForDepthEstimation

try:
    torch.multiprocessing.set_sharing_strategy("file_system")
except Exception:
    pass
from kitti_dataset import ROOT, KittiJointDataset, load_split

MODEL_ID = os.environ.get("MODEL_ID", "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf")
LOSS = os.environ.get("LOSS", "dmask")
assert LOSS in ("uniform", "box", "dmask", "mad"), LOSS
SEED = int(os.environ.get("SEED", 0))
EPOCHS = int(os.environ.get("EPOCHS", 10))
OBJ_W = float(os.environ.get("OBJ_W", 5))
DM_TAU = float(os.environ.get("DM_TAU", 0.15))
DM_MIN = float(os.environ.get("DM_MIN", 1.5))
BG_W = float(os.environ.get("BG_W", 1))   # dmask only: weight for box pixels the mask drops (1 = paper-2 default)
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 6))
TAG = os.environ.get("TAG", f"da_{LOSS}")
H, W, B = 266, 868, 4
LR_ENC, LR_DEC = 5e-6, 5e-5          # standard DA fine-tuning: pretrained encoder 10x lower lr
MAX_D = 80.0
OUT = "models/da"
os.makedirs(OUT, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def object_mask(depth, boxes, consistent, mad=False):
    Hh, Ww = depth.shape
    om = torch.zeros(Hh, Ww, dtype=torch.bool)
    for x1, y1, x2, y2 in boxes:
        ys, ye = max(int(y1), 0), min(int(y2) + 1, Hh)
        xs, xe = max(int(x1), 0), min(int(x2) + 1, Ww)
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
        if mad:
            band = 2.5 * (1.4826 * float((d[v] - med).abs().median()) + 1e-6)
        else:
            band = max(DM_MIN, DM_TAU * float(med))
        om[ys:ye, xs:xe] |= v & ((d - med).abs() <= band)
    return om


class KDS(Dataset):
    def __init__(self, ids, train):
        self.base, self.train = KittiJointDataset(ROOT, ids), train

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        s = self.base[i]
        _, H0, W0 = s["image"].shape
        img = F.interpolate(s["image"][None], (H, W), mode="bilinear", align_corners=False)[0]
        depth = F.interpolate(s["depth"][None, None], (H, W), mode="nearest")[0, 0]
        boxes = s["boxes"].numpy().copy()
        if len(boxes):
            boxes[:, [0, 2]] *= W / W0
            boxes[:, [1, 3]] *= H / H0
        if self.train:
            if random.random() < 0.5:
                img, depth = torch.flip(img, [2]), torch.flip(depth, [1])
                if len(boxes):
                    x1, x2 = boxes[:, 0].copy(), boxes[:, 2].copy()
                    boxes[:, 0], boxes[:, 2] = W - x2, W - x1
            if random.random() < 0.5:
                img = (img * random.uniform(0.8, 1.2)).clamp(0, 1)
        if LOSS == "uniform":
            w = torch.ones(H, W)
        else:
            om = object_mask(depth, boxes, LOSS in ("dmask", "mad"), LOSS == "mad")
            w = 1.0 + (OBJ_W - 1.0) * om.float()
            if LOSS in ("dmask", "mad") and BG_W != 1:
                inbox = object_mask(depth, boxes, False) & ~om
                w = w + (BG_W - 1.0) * inbox.float()
        return img, depth, w


def predict(model, img):
    x = (img - MEAN.to(img.device)) / STD.to(img.device)
    pd = model(pixel_values=x).predicted_depth
    if pd.shape[-2:] != (H, W):
        pd = F.interpolate(pd[:, None], (H, W), mode="bilinear", align_corners=False)[:, 0]
    return pd


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    print(f"device {DEV} | LOSS {LOSS} | seed {SEED} | tag {TAG} | epochs {EPOCHS} | BG_W {BG_W}", flush=True)
    tr = DataLoader(KDS(load_split("train.txt"), True), batch_size=B, shuffle=True, drop_last=True,
                    num_workers=NUM_WORKERS, persistent_workers=NUM_WORKERS > 0)
    va = DataLoader(KDS(load_split("val.txt"), False), batch_size=B, shuffle=False,
                    num_workers=NUM_WORKERS, persistent_workers=NUM_WORKERS > 0)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(DEV)
    enc = [p for n, p in model.named_parameters() if n.startswith("backbone")]
    dec = [p for n, p in model.named_parameters() if not n.startswith("backbone")]
    opt = torch.optim.AdamW([dict(params=enc, lr=LR_ENC), dict(params=dec, lr=LR_DEC)], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(tr))

    start, resume = 0, os.path.join(OUT, f"{TAG}_s{SEED}_resume.pt")
    if os.path.exists(resume):
        st = torch.load(resume, map_location=DEV)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start = st["epoch"] + 1
        print(f"resumed at epoch {start}", flush=True)

    for ep in range(start, EPOCHS):
        model.train(); run = 0.0; nb = 0
        for img, depth, wmap in tr:
            img, depth, wmap = img.to(DEV), depth.to(DEV), wmap.to(DEV)
            pd = predict(model, img)
            valid = (depth > 1e-3) & (depth < MAX_D)
            w = wmap[valid]
            loss = ((pd - depth).abs()[valid] * w).sum() / w.sum().clamp(min=1e-6)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            run += loss.item(); nb += 1
        model.eval(); se = 0.0; n = 0
        with torch.no_grad():
            for img, depth, _ in va:
                img, depth = img.to(DEV), depth.to(DEV)
                pd = predict(model, img).clamp(1e-3, MAX_D)
                valid = (depth > 1e-3) & (depth < MAX_D)
                se += ((pd - depth).abs() / depth)[valid].sum().item(); n += int(valid.sum())
        print(f"ep {ep:2d} | train L1 {run / nb:.3f} | val AbsRel {se / max(n, 1):.4f}", flush=True)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep),
                   resume + ".tmp")
        os.replace(resume + ".tmp", resume)

    torch.save(model.state_dict(), os.path.join(OUT, f"{TAG}_s{SEED}_last.pt"))
    if os.path.exists(resume):
        os.remove(resume)
    print(f"done [{TAG} s{SEED}]", flush=True)


if __name__ == "__main__":
    main()
