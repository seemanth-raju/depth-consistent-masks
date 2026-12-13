"""mask_quality_vk.py - how well does each object-mask rule recover the true object pixels? (no training)

For every vehicle box in the Virtual KITTI 2 val scenes (camera 0, truncation <= 0.5, box >= 8 px), candidate
masks are computed from the box and the GT depth only, exactly as a training loss would, and compared with the
vehicle's true instance mask (instanceSegmentation PNGs, pixel value = trackID + 1; the offset is auto-checked):
  box        all box pixels (box weighting)
  shrink     central region of the box (half width, half height)
  mad        |d - median| <= 2.5 * 1.4826 * MAD
  hist       nearest depth cluster (gap > band) holding >= 25% of box pixels
  dcmask     |d - median| <= max(1.5 m, 0.15 * median)   (ours, default)
Per rule: precision, recall, IoU vs the true mask, the share of background pixels rejected, and the share of
occluder pixels (other vehicles) rejected; overall and by box fill (occupancy_ratio) group.
Run:  python mask_quality_vk.py | tee mask_quality_vk.txt
"""
import glob
import os
import numpy as np
import cv2
from PIL import Image
os.environ["DATASET"] = "vkitti2"
import train_joint_v2 as tj

MAX_D = 80.0
TAU, DMIN = 0.15, 1.5
RULES = ["box", "shrink", "mad", "hist", "dcmask"]
GROUPS = [("fill>=0.85", 0.85, 1.01), ("fill 0.5-0.85", 0.5, 0.85), ("fill<0.5", 0.0, 0.5)]


def read_boxes(d):
    out = {}
    with open(os.path.join(d, "bbox.txt")) as f:
        next(f)
        for line in f:
            p = line.split()
            if int(p[1]) != 0:
                continue
            l, r, t, b = int(float(p[3])), int(float(p[4])), int(float(p[5])), int(float(p[6]))
            if float(p[8]) > 0.5 or r - l < 8 or b - t < 8:
                continue
            out.setdefault(int(p[0]), []).append((int(p[2]), l, t, r + 1, b + 1, float(p[9])))
    return out


def inst_path(d, frame):
    c = glob.glob(os.path.join(d, "frames", "instanceSegmentation", "Camera_0", f"*_{frame:05d}.png"))
    return c[0] if c else None


def rule_masks(g):
    """g: GT depth inside the box (h, w). Returns {rule: bool mask (h, w)} over valid pixels."""
    v = (g > 1e-3) & (g < MAX_D)
    h, w = g.shape
    out = {"box": v.copy()}
    s = np.zeros_like(v); s[h // 4:h - h // 4, w // 4:w - w // 4] = True
    out["shrink"] = v & s
    if v.sum() < 4:
        for k in ("mad", "hist", "dcmask"):
            out[k] = np.zeros_like(v)
        return out
    dv = g[v]
    med = np.median(dv)
    mad = 1.4826 * np.median(np.abs(dv - med)) + 1e-6
    out["mad"] = v & (np.abs(g - med) <= 2.5 * mad)
    band = max(DMIN, TAU * med)
    out["dcmask"] = v & (np.abs(g - med) <= band)
    srt = np.sort(dv)
    cuts = np.where(np.diff(srt) > np.maximum(DMIN, TAU * srt[:-1]))[0]
    lo = 0
    chosen = None
    for c in list(cuts) + [len(srt) - 1]:
        seg = srt[lo:c + 1]
        if len(seg) >= 0.25 * len(srt):
            chosen = (seg[0], seg[-1]); break
        lo = c + 1
    if chosen is None:
        chosen = (srt[0], srt[-1])
    out["hist"] = v & (g >= chosen[0]) & (g <= chosen[1])
    return out


def main():
    ds = tj.VKittiJointDataset(tj.VROOT, tj.VAL_SCENES)
    seen = set()
    stats = {(r, gname): np.zeros(6) for r in RULES for gname, _, _ in GROUPS + [("all", 0, 2)]}
    # columns: tp, fp, fn, bg_total, bg_rejected, occ_total ... occ_rejected kept separately
    occ = {(r, gname): np.zeros(2) for r in RULES for gname, _, _ in GROUPS + [("all", 0, 2)]}
    offset, checked, n_obj, missing = None, [], 0, 0
    for it in ds.items:
        key = (it["scene"], it["var"], it["frame"])
        if key in seen:
            continue
        seen.add(key)
        d = os.path.join(tj.VROOT, it["scene"], it["var"])
        boxes = read_boxes(d).get(it["frame"], [])
        if not boxes:
            continue
        ip = inst_path(d, it["frame"])
        if ip is None:
            missing += 1; continue
        im = Image.open(ip)
        if offset is None and not checked:
            arr0 = np.array(im)
            print(f"instance PNG: mode {im.mode}, shape {arr0.shape}, dtype {arr0.dtype}, "
                  f"{len(np.unique(arr0.reshape(-1, arr0.shape[-1]) if arr0.ndim == 3 else arr0, axis=0))} distinct values", flush=True)
        inst = np.array(im)        # palette PNG -> per-pixel instance index (cv2 would return colours)
        if inst.ndim == 3:
            raise SystemExit("instance PNG is RGB, not indexed; paste this line to Claude to adapt the decoder")
        depth = cv2.imread(it["depth"], cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH).astype(np.float32) / 100.0
        for tid, l, t, r, b, fill in boxes:
            l, t, r, b = max(0, l), max(0, t), min(depth.shape[1], r), min(depth.shape[0], b)
            g, ins = depth[t:b, l:r], inst[t:b, l:r].astype(np.int64)
            if offset is None:
                checked.append(((ins == tid + 1).mean(), (ins == tid).mean()))
                if len(checked) == 50:
                    c = np.array(checked).mean(0)
                    offset = 1 if c[0] >= c[1] else 0
                    print(f"instance id encoding: value = trackID + {offset} "
                          f"(mean box share: +1 -> {c[0]:.2f}, +0 -> {c[1]:.2f}; should be ~0.6-0.8)", flush=True)
                continue
            truth = ins == tid + offset
            other = (ins > 0) & ~truth
            v = (g > 1e-3) & (g < MAX_D)
            bg = v & (ins == 0)
            masks = rule_masks(g)
            n_obj += 1
            for gname, lo_, hi_ in GROUPS + [("all", 0, 2)]:
                if not lo_ <= fill < hi_:
                    continue
                for rname, m in masks.items():
                    tp = (m & truth).sum(); fp = (m & ~truth & v).sum(); fn = (~m & truth & v).sum()
                    stats[(rname, gname)] += [tp, fp, fn, bg.sum(), (bg & ~m).sum(), 0]
                    occ[(rname, gname)] += [(other & v).sum(), (other & v & ~m).sum()]
    print(f"{n_obj} vehicles evaluated ({missing} frames without instance masks)\n")
    print(f"{'rule':8s} {'group':14s} {'precision':>9s} {'recall':>7s} {'IoU':>6s} {'bg rejected':>12s} {'occluder rejected':>18s}")
    for gname, _, _ in [("all", 0, 2)] + GROUPS:
        for rname in RULES:
            tp, fp, fn, bgt, bgr, _ = stats[(rname, gname)]
            ot, orj = occ[(rname, gname)]
            if tp + fp + fn == 0:
                continue
            print(f"{rname:8s} {gname:14s} {tp / max(tp + fp, 1):9.3f} {tp / max(tp + fn, 1):7.3f} "
                  f"{tp / max(tp + fp + fn, 1):6.3f} {bgr / max(bgt, 1):12.3f} {orj / max(ot, 1):18.3f}")
        print()


if __name__ == "__main__":
    main()
