"""make_mask_fig_vk.py - figure of the supervision masks themselves (no training): for a clean, a moderately
contaminated and a heavily contaminated vehicle box of the Virtual KITTI 2 validation scene, the full box, the
fixed-band and the MAD-band depth-consistent masks, coloured against the true instance mask:
  green = mask pixel on the vehicle, red = mask pixel on background or another vehicle, blue = vehicle pixel missed.
Vehicles are not hand-picked: within each box-fill group we take the vehicle whose fixed-band IoU is the group median.
Run in experiments/:  python make_mask_fig_vk.py   -> fig_masks.pdf / .png"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
os.environ["DATASET"] = "vkitti2"
import train_joint_v2 as tj
from mask_quality_vk import read_boxes, inst_path, rule_masks

GROUPS = [("clean box (fill $\\geq$ 0.85)", 0.85, 1.01), ("moderately contaminated (0.5-0.85)", 0.5, 0.85),
          ("heavily contaminated (fill < 0.5)", 0.0, 0.5)]
STEP = int(os.environ.get("STEP", 10))


def iou(m, t, v):
    m, t = m & v, t & v
    return (m & t).sum() / max((m | t).sum(), 1)


def overlay(gray, m, truth, v):
    out = np.repeat((gray * 0.45)[..., None], 3, 2).astype(np.uint8)
    out[m & truth & v] = (40, 200, 60)
    out[m & ~truth & v] = (230, 50, 40)
    out[~m & truth & v] = (60, 110, 240)
    return out


def main():
    ds = tj.VKittiJointDataset(tj.VROOT, tj.VAL_SCENES)
    cand = {g[0]: [] for g in GROUPS}
    for i, it in enumerate(ds.items):
        if it["var"] != "clone" or i % STEP:
            continue
        d = os.path.join(tj.VROOT, it["scene"], it["var"])
        ip = inst_path(d, it["frame"])
        boxes = read_boxes(d).get(it["frame"], [])
        if ip is None or not boxes:
            continue
        inst = np.array(Image.open(ip)).astype(np.int64)
        for tid, l, t, r, b, fill in boxes:
            if b - t < 40 or r - l < 40:
                continue
            for name, lo, hi in GROUPS:
                if lo <= fill < hi:
                    cand[name].append((i, tid, l, t, r, b, fill))
    rows = []
    for name, _, _ in GROUPS:
        scored = []
        for i, tid, l, t, r, b, fill in cand[name]:
            s = ds[i]
            g = s["depth"].numpy()[t:b, l:r]
            truth = np.array(Image.open(inst_path(os.path.join(tj.VROOT, ds.items[i]["scene"], ds.items[i]["var"]),
                                                  ds.items[i]["frame"]))).astype(np.int64)[t:b, l:r] == tid + 1
            v = (g > 1e-3) & (g < 80)
            scored.append((iou(rule_masks(g)["dcmask"], truth, v), i, tid, l, t, r, b, fill))
        if not scored:
            continue
        scored.sort()
        rows.append((name, scored[len(scored) // 2], len(scored)))
    cols = ["Image", "GT depth", "Full box", "DC-Mask, fixed band", "DC-Mask, MAD band"]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(15, 3.1 * len(rows)))
    axes = np.atleast_2d(axes)
    for r_, (name, (_, i, tid, l, t, r, b, fill), n) in enumerate(rows):
        s = ds[i]
        rgb = (s["image"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)[t:b, l:r]
        g = s["depth"].numpy()[t:b, l:r]
        it = ds.items[i]
        truth = np.array(Image.open(inst_path(os.path.join(tj.VROOT, it["scene"], it["var"]), it["frame"]))).astype(np.int64)[t:b, l:r] == tid + 1
        v = (g > 1e-3) & (g < 80)
        masks = rule_masks(g)
        gray = rgb.mean(2)
        axes[r_, 0].imshow(rgb); axes[r_, 0].set_ylabel(f"{name}\nfill {fill:.2f}", fontsize=10)
        axes[r_, 1].imshow(np.where(v, g, np.nan), cmap="viridis")
        for c_, key in ((2, "box"), (3, "dcmask"), (4, "mad")):
            m = masks[key]
            tp, sel = (m & truth & v).sum(), (m & v).sum()
            axes[r_, c_].imshow(overlay(gray, m, truth, v))
            axes[r_, c_].set_title(f"precision {tp / max(sel, 1):.2f}  recall {tp / max((truth & v).sum(), 1):.2f}  IoU {iou(m, truth, v):.2f}", fontsize=9)
        print(f"{name}: frame {it['scene']}/{it['var']}/{it['frame']} track {tid}, fill {fill:.2f}, median of {n} vehicles")
    for c_, cname in enumerate(cols):
        axes[0, c_].set_title(cname + ("\n" + axes[0, c_].get_title() if axes[0, c_].get_title() else ""), fontsize=10)
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    fig.savefig("fig_masks.pdf", bbox_inches="tight"); fig.savefig("fig_masks.png", dpi=200, bbox_inches="tight")
    print("wrote fig_masks.pdf / .png")


if __name__ == "__main__":
    main()
