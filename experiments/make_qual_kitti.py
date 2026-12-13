"""make_qual_kitti.py - qualitative figure: per-pixel depth error of box weighting vs DC-Mask (fixed / MAD band),
Depth Anything V2-Small, seed 0, standard KITTI val. Frames are NOT hand-picked: among val frames with enough object
LiDAR points, we take those at the 20th, 50th and 80th percentile of the per-frame change in box-region AbsRel
(MAD band vs box). Run in the repository root:  CUDA_VISIBLE_DEVICES=0 python make_qual_kitti.py
Writes fig_qualitative.pdf / .png and prints the chosen frames."""
import os
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoModelForDepthEstimation
from kitti_dataset import ROOT, KittiJointDataset, load_split

MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
TAGS = [("da_box", "Box weighting"), ("da_dmask", "DC-Mask, fixed band"), ("da_mad", "DC-Mask, MAD band")]
N_SCAN = int(os.environ.get("N_SCAN", 1200))
H, W, MAX_D, VMAX = 266, 868, 80.0, 0.3
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(DEV)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(DEV)


def load(tag):
    m = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(DEV)
    m.load_state_dict(torch.load(f"models/da/{tag}_s0_last.pt", map_location=DEV))
    return m.eval()


@torch.no_grad()
def predict(m, img):
    x = F.interpolate(img[None].to(DEV), (H, W), mode="bilinear", align_corners=False)
    pd = m(pixel_values=(x - MEAN) / STD).predicted_depth[:, None]
    pd = F.interpolate(pd.float(), img.shape[1:], mode="bilinear", align_corners=False)[0, 0]
    return pd.clamp(1e-3, MAX_D).cpu().numpy()


def box_mask(shape, boxes):
    m = np.zeros(shape, bool)
    for x1, y1, x2, y2 in boxes:
        m[int(max(y1, 0)):int(y2) + 1, int(max(x1, 0)):int(x2) + 1] = True
    return m


def main():
    ids = load_split("val.txt")[:N_SCAN]
    ds = KittiJointDataset(ROOT, ids)
    models = {t: load(t) for t, _ in TAGS}
    rows = []
    for i in range(len(ds)):
        s = ds[i]
        gt = s["depth"].numpy(); boxes = s["boxes"].numpy()
        v = (gt > 1e-3) & (gt < MAX_D)
        bm = box_mask(gt.shape, boxes) & v
        if len(boxes) < 2 or bm.sum() < 400:
            continue
        err = {t: np.abs(predict(models[t], s["image"]) - gt) / np.maximum(gt, 1e-3) for t, _ in TAGS}
        rows.append((float(err["da_mad"][bm].mean() / err["da_box"][bm].mean() - 1), i))
        if len(rows) % 100 == 0:
            print(f"  scanned {len(rows)} frames", flush=True)
    rows.sort()
    pick = [rows[int(q * (len(rows) - 1))] for q in (0.2, 0.5, 0.8)]
    print("frames (change MAD vs box in box region):", [(ids[i], f"{100 * c:+.1f}%") for c, i in pick])
    fig, axes = plt.subplots(len(TAGS) + 1, 3, figsize=(15, 6.6))
    for col, (c, i) in enumerate(pick):
        s = ds[i]
        rgb = (s["image"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        gt = s["depth"].numpy(); boxes = s["boxes"].numpy()
        v = (gt > 1e-3) & (gt < MAX_D); bm = box_mask(gt.shape, boxes) & v
        im0 = rgb.copy()
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(im0, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
        axes[0, col].imshow(im0)
        axes[0, col].set_title(f"KITTI {ids[i]}: box-region error {100 * c:+.1f}% (MAD vs box)", fontsize=10)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        for row, (t, name) in enumerate(TAGS, start=1):
            e = np.abs(predict(models[t], s["image"]) - gt) / np.maximum(gt, 1e-3)
            e_map = np.where(v, np.minimum(e, VMAX), 0).astype(np.float32)
            e_map = cv2.dilate(e_map, np.ones((3, 3), np.uint8))          # make sparse LiDAR points visible
            vis = cv2.dilate(v.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            col_map = (plt.cm.magma(e_map / VMAX)[..., :3] * 255).astype(np.uint8)
            base = np.repeat((gray * 0.35)[..., None], 3, 2).astype(np.uint8)
            out = np.where(vis[..., None], col_map, base)
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
            axes[row, col].imshow(out)
            axes[row, col].text(8, 30, f"{name}: box AbsRel {e[bm].mean():.3f}", color="white", fontsize=8,
                                bbox=dict(facecolor="black", alpha=0.6, pad=2, linewidth=0))
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([])
    sm = plt.cm.ScalarMappable(cmap="magma", norm=plt.Normalize(0, VMAX))
    cb = fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.012, pad=0.01)
    cb.set_label("AbsRel at LiDAR points")
    fig.savefig("fig_qualitative.pdf", bbox_inches="tight"); fig.savefig("fig_qualitative.png", dpi=200, bbox_inches="tight")
    print("wrote fig_qualitative.pdf / .png")


if __name__ == "__main__":
    main()
