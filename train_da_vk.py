"""train_da_vk.py - Depth Anything V2-Small fine-tuning on Virtual KITTI 2 (second dataset), same recipe as
train_da_kitti.py; uses the VKITTI2 loader and scene split of train_joint_v2 (DATASET=vkitti2).

LOSS=uniform   plain masked L1 on LiDAR pixels (the standard fine-tuning baseline)
LOSS=box       pixels inside GT 2D boxes weighted OBJ_W (paper-1 style / box-based object supervision)
LOSS=dmask     only box pixels within max(DM_MIN, DM_TAU*median) of the box's median depth weighted OBJ_W (ours)
Alternative masks (reviewer controls; weight OBJ_W on the mask, 1 elsewhere):
LOSS=shrink    central half-width x half-height region of each box
LOSS=mad       box pixels with |d - median| <= 2.5 * 1.4826 * MAD
LOSS=hist      nearest depth cluster (gap > band) holding >= 25% of the box's pixels
LOSS=oracle    true instance mask of the box's vehicle (instanceSegmentation PNG, value = trackID + 1)
Matched supervision-budget controls (same number of up-weighted pixels per box as dmask):
LOSS=rand_k    k random box pixels, k = number of dmask pixels in that box (resampled every time)
LOSS=center_k  the k box pixels nearest the box centre (elliptical distance)
LOSS=box_wk    every box pixel, extra weight scaled so the box's total extra weight equals dmask's
STATS=N        no training: print the mean up-weighted share of box pixels for this LOSS over N train samples
Env: SEED (0), EPOCHS (10), OBJ_W (5), DM_TAU (0.15), DM_MIN (1.5), NUM_WORKERS (6), TAG (da_<LOSS>)
Saves models/da_vk/<TAG>_s<SEED>_last.pt ; auto-resumes from models/da_vk/<TAG>_s<SEED>_resume.pt
"""
import os
import random
import glob
import numpy as np
import cv2
import torch
from PIL import Image
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForDepthEstimation

try:
    torch.multiprocessing.set_sharing_strategy("file_system")
except Exception:
    pass
os.environ["DATASET"] = "vkitti2"
import train_joint_v2 as tj

MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
LOSS = os.environ.get("LOSS", "dmask")
NEW_LOSSES = ("shrink", "mad", "hist", "oracle", "rand_k", "center_k", "box_wk")
assert LOSS in ("uniform", "box", "dmask") + NEW_LOSSES, LOSS
SEED = int(os.environ.get("SEED", 0))
EPOCHS = int(os.environ.get("EPOCHS", 10))
OBJ_W = float(os.environ.get("OBJ_W", 5))
DM_TAU = float(os.environ.get("DM_TAU", 0.15))
DM_MIN = float(os.environ.get("DM_MIN", 1.5))
BG_W = float(os.environ.get("BG_W", 1))   # dmask only: weight for box pixels the mask drops (1 = paper-2 default)
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 6))
MATCH = os.environ.get("MATCH", "fixed")   # rand_k / center_k / box_wk: match the budget of the "fixed" or "mad" band
ALL_BOXES = os.environ.get("ALL_BOXES") == "1"   # train on every vehicle box (truncation <= 0.5, side >= 8 px), no fill filter
TAG = os.environ.get("TAG", f"da_{LOSS}")
H, W, B = 266, 868, 4
LR_ENC, LR_DEC = 5e-6, 5e-5          # standard DA fine-tuning: pretrained encoder 10x lower lr
MAX_D = 80.0
OUT = "models/da_vk"
SAMPLES_PER_EPOCH = 5947        # same steps per epoch as the KITTI recipe
os.makedirs(OUT, exist_ok=True)
DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def object_mask(depth, boxes, consistent):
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
        om[ys:ye, xs:xe] |= v & ((d - med).abs() <= max(DM_MIN, DM_TAU * float(med)))
    return om


def _box_rule(d, v, rule, free=None):
    """d, v: numpy depth / train-valid mask of one box (h, w); free: pixels not yet picked by an earlier box
    (rand_k / center_k, so overlapping boxes do not share picks). Returns (mask, extra_weight_scale)."""
    h, w = d.shape
    if rule == "shrink":
        m = np.zeros_like(v); m[h // 4:h - h // 4, w // 4:w - w // 4] = True
        return v & m, 1.0
    if v.sum() < 4:
        return np.zeros_like(v), 1.0
    dv = d[v]
    med = float(np.median(dv))
    if rule == "mad":
        mad = 1.4826 * float(np.median(np.abs(dv - med))) + 1e-6
        return v & (np.abs(d - med) <= 2.5 * mad), 1.0
    if rule == "hist":
        srt = np.sort(dv)
        cuts = np.where(np.diff(srt) > np.maximum(DM_MIN, DM_TAU * srt[:-1]))[0]
        lo, chosen = 0, (srt[0], srt[-1])
        for c in list(cuts) + [len(srt) - 1]:
            if c + 1 - lo >= 0.25 * len(srt):
                chosen = (srt[lo], srt[c]); break
            lo = c + 1
        return v & (d >= chosen[0]) & (d <= chosen[1]), 1.0
    # matched-budget controls: k = dmask pixel count in this box (dmask median over d > 0, exactly as object_mask)
    pos = d > 0
    if pos.sum() < 4:
        return np.zeros_like(v), 1.0
    medp = float(np.median(d[pos]))
    if MATCH == "mad":
        bandp = 2.5 * (1.4826 * float(np.median(np.abs(d[v] - float(np.median(d[v]))))) + 1e-6)
        k = int((v & (np.abs(d - float(np.median(d[v]))) <= bandp)).sum())
    else:
        k = int((v & pos & (np.abs(d - medp) <= max(DM_MIN, DM_TAU * medp))).sum())
    n = int(v.sum())
    if k == 0:
        return np.zeros_like(v), 1.0
    if rule == "box_wk":
        return v.copy(), k / n
    idx = np.flatnonzero(v & free)
    k = min(k, idx.size)
    if k == 0:
        return np.zeros_like(v), 1.0
    if rule == "rand_k":
        pick = np.random.choice(idx, size=k, replace=False)
    else:  # center_k
        yy, xx = np.divmod(idx, w)
        dist = ((xx + 0.5 - w / 2) / max(w, 1)) ** 2 + ((yy + 0.5 - h / 2) / max(h, 1)) ** 2
        pick = idx[np.argsort(dist, kind="stable")[:k]]
    m = np.zeros(h * w, dtype=bool); m[pick] = True
    return m.reshape(h, w), 1.0


def rule_weights(depth, boxes, rule, oracle=None):
    """Weight map (H, W) for the new LOSS modes. oracle: bool (H, W) true-object mask (LOSS=oracle only)."""
    d = depth.numpy()
    v = (d > 1e-3) & (d < MAX_D)
    extra = np.zeros(d.shape, dtype=np.float32)
    if rule == "oracle":
        extra[oracle & v] = OBJ_W - 1.0
        return torch.from_numpy(1.0 + extra)
    Hh, Ww = d.shape
    for x1, y1, x2, y2 in boxes:
        ys, ye = max(int(y1), 0), min(int(y2) + 1, Hh)
        xs, xe = max(int(x1), 0), min(int(x2) + 1, Ww)
        if ye <= ys or xe <= xs:
            continue
        sub = extra[ys:ye, xs:xe]
        m, sc = _box_rule(d[ys:ye, xs:xe], v[ys:ye, xs:xe], rule, sub == 0)
        if rule == "box_wk":
            sub += m * (OBJ_W - 1.0) * sc                     # additive, so the image total matches dmask's
        else:
            np.maximum(sub, m * (OBJ_W - 1.0) * sc, out=sub)   # overlapping boxes: OR, as in object_mask
    return torch.from_numpy(1.0 + extra)


_BBOX_CACHE = {}


def _track_boxes(scene, var):
    key = (scene, var)
    if key not in _BBOX_CACHE:
        out = {}
        with open(os.path.join(tj.VROOT, scene, var, "bbox.txt")) as f:
            next(f)
            for line in f:
                p = line.split()
                if int(p[1]) != 0:
                    continue
                out.setdefault(int(p[0]), []).append((int(p[2]), float(p[3]), float(p[5]), float(p[4]), float(p[6])))
        _BBOX_CACHE[key] = out
    return _BBOX_CACHE[key]


def oracle_mask(item, boxes0, H0, W0):
    """True object pixels of the loader's boxes (original image coords), at (H0, W0). Box -> trackID by
    matching coordinates in bbox.txt; if no match, the most frequent non-zero instance id inside the box."""
    d = os.path.join(tj.VROOT, item["scene"], item["var"])
    c = glob.glob(os.path.join(d, "frames", "instanceSegmentation", "Camera_0", f"*_{item['frame']:05d}.png"))
    if not c:
        raise FileNotFoundError(f"no instance PNG for {d} frame {item['frame']}")
    inst = np.array(Image.open(c[0]))
    if inst.ndim != 2:
        raise SystemExit("instance PNG is not indexed (palette); oracle needs per-pixel ids")
    if inst.shape != (H0, W0):
        inst = cv2.resize(inst.astype(np.int32), (W0, H0), interpolation=cv2.INTER_NEAREST)
    rows = _track_boxes(item["scene"], item["var"]).get(item["frame"], [])
    om = np.zeros((H0, W0), dtype=bool)
    for x1, y1, x2, y2 in boxes0:
        ys, ye = max(int(y1), 0), min(int(y2) + 1, H0)
        xs, xe = max(int(x1), 0), min(int(x2) + 1, W0)
        if ye <= ys or xe <= xs:
            continue
        best, tid = 1e9, None
        for t, l, tp, r, b in rows:
            e = max(abs(l - x1), abs(tp - y1), abs(r - x2), abs(b - y2))
            if e < best:
                best, tid = e, t
        ins = inst[ys:ye, xs:xe]
        if tid is not None and best <= 3:
            iid = tid + 1
        else:
            nz = ins[ins > 0]
            if nz.size == 0:
                continue
            iid = int(np.bincount(nz.ravel()).argmax())
            ORACLE_FALLBACK[0] += 1
        om[ys:ye, xs:xe] |= ins == iid
        ORACLE_FALLBACK[1] += 1
    return om


def all_boxes(item):
    """Every camera-0 vehicle box of the frame from bbox.txt (original image coords), without the loader's
    box-fill (occupancy) filter; truncation <= 0.5 and side >= 8 px are kept, as in mask_quality_vk.py."""
    out = []
    key = (item["scene"], item["var"])
    if key not in _ALLBOX_CACHE:
        rows = {}
        with open(os.path.join(tj.VROOT, item["scene"], item["var"], "bbox.txt")) as f:
            next(f)
            for line in f:
                p = line.split()
                if int(p[1]) != 0:
                    continue
                l, r, t, b = float(p[3]), float(p[4]), float(p[5]), float(p[6])
                if float(p[8]) > 0.5 or r - l < 8 or b - t < 8:
                    continue
                rows.setdefault(int(p[0]), []).append((l, t, r + 1, b + 1))
        _ALLBOX_CACHE[key] = rows
    out = _ALLBOX_CACHE[key].get(item["frame"], [])
    return np.asarray(out, dtype=np.float32).reshape(-1, 4)


_ALLBOX_CACHE = {}
ORACLE_FALLBACK = [0, 0]   # (boxes matched by majority id, all boxes) - per worker, printed in STATS mode


class KDS(Dataset):
    def __init__(self, ids, train):
        self.base, self.train = tj.VKittiJointDataset(tj.VROOT, ids), train

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        s = self.base[i]
        _, H0, W0 = s["image"].shape
        img = F.interpolate(s["image"][None], (H, W), mode="bilinear", align_corners=False)[0]
        depth = F.interpolate(s["depth"][None, None], (H, W), mode="nearest")[0, 0]
        boxes = all_boxes(self.base.items[i]) if ALL_BOXES else s["boxes"].numpy().copy()
        boxes0 = boxes.copy()
        if len(boxes):
            boxes[:, [0, 2]] *= W / W0
            boxes[:, [1, 3]] *= H / H0
        if LOSS in NEW_LOSSES:   # weights from the unflipped sample, then flipped with it (uniform/box/dmask unchanged)
            om0 = None
            if LOSS == "oracle":
                om0 = oracle_mask(self.base.items[i], boxes0, H0, W0)
                om0 = F.interpolate(torch.from_numpy(om0)[None, None].float(), (H, W), mode="nearest")[0, 0].numpy() > 0.5
            w = rule_weights(depth, boxes[:, :4] if len(boxes) else boxes, LOSS, om0)
            if self.train:
                if random.random() < 0.5:
                    img, depth, w = torch.flip(img, [2]), torch.flip(depth, [1]), torch.flip(w, [1])
                if random.random() < 0.5:
                    img = (img * random.uniform(0.8, 1.2)).clamp(0, 1)
            return img, depth, w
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
            om = object_mask(depth, boxes, LOSS == "dmask")
            w = 1.0 + (OBJ_W - 1.0) * om.float()
            if LOSS == "dmask" and BG_W != 1:
                inbox = object_mask(depth, boxes, False) & ~om
                w = w + (BG_W - 1.0) * inbox.float()
        return img, depth, w


def predict(model, img):
    x = (img - MEAN.to(img.device)) / STD.to(img.device)
    pd = model(pixel_values=x).predicted_depth
    if pd.shape[-2:] != (H, W):
        pd = F.interpolate(pd[:, None], (H, W), mode="bilinear", align_corners=False)[:, 0]
    return pd


def stats(n):
    """Mean up-weighted share of (valid) box pixels and mean extra weight per image, for this LOSS."""
    random.seed(SEED); np.random.seed(SEED)
    ds = KDS(tj.TRAIN_SCENES, False)
    idx = np.random.RandomState(0).choice(len(ds), size=min(n, len(ds)), replace=False)
    share, extra = [], []
    for j, i in enumerate(idx):
        img, depth, w = ds[int(i)]
        boxes = ds.base[int(i)]["boxes"].numpy()
        v = (depth > 1e-3) & (depth < MAX_D)
        inbox = torch.zeros_like(v)
        if len(boxes):
            _, H0, W0 = ds.base[int(i)]["image"].shape
            b = boxes.copy(); b[:, [0, 2]] *= W / W0; b[:, [1, 3]] *= H / H0
            inbox = object_mask(depth, b[:, :4], False) & v
        up = (w > 1.0) & v
        if inbox.sum() > 0:
            share.append(float((up & inbox).sum()) / float(inbox.sum()))
        extra.append(float((w[v] - 1.0).sum()))
    print(f"LOSS {LOSS}: {len(idx)} samples | up-weighted share of box pixels {np.mean(share):.3f} "
          f"| mean extra weight per image {np.mean(extra):.0f}", flush=True)
    if LOSS == "oracle":
        print(f"oracle: {ORACLE_FALLBACK[0]} of {ORACLE_FALLBACK[1]} boxes fell back to the majority instance id", flush=True)


def main():
    if int(os.environ.get("STATS", 0)) > 0:
        return stats(int(os.environ["STATS"]))
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    print(f"device {DEV} | LOSS {LOSS} | seed {SEED} | tag {TAG} | epochs {EPOCHS} | BG_W {BG_W} | ALL_BOXES {ALL_BOXES}", flush=True)
    tr_ds = KDS(tj.TRAIN_SCENES, True)
    sampler = torch.utils.data.RandomSampler(tr_ds, replacement=True, num_samples=SAMPLES_PER_EPOCH)
    tr = DataLoader(tr_ds, batch_size=B, sampler=sampler, drop_last=True,
                    num_workers=NUM_WORKERS, persistent_workers=NUM_WORKERS > 0)
    va = DataLoader(KDS(tj.VAL_SCENES, False), batch_size=B, shuffle=False,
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
