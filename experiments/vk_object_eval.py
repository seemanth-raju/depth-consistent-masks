"""vk_object_eval.py - per-object analysis on Virtual KITTI 2 val (no training; evaluates saved models).

For every vehicle in bbox.txt / pose.txt (camera 0, truncation <= 0.5, box >= 8 px), using its true 3D centre
depth Z (camera_space_Z) and length L from pose.txt:
  1. per-object depth error (AbsRel) on the object's pixels: GT pixels inside its box with |d - Z| <= max(3 m, 0.6 L)
     grouped by visibility (occupancy_ratio): visible >= 0.85, partly occluded 0.5-0.85,
     heavily occluded < 0.5 (never used as training boxes: the loader drops them);
  2. downstream object distance: median predicted depth in the central half of the box vs the GT median in the same
     region (MAE in metres, relative error, share within 5%), so better object depth -> better object distance.
Paired comparison: share of objects whose AbsRel improves over the reference of the same seed.
Run:  CUDA_VISIBLE_DEVICES=0 python vk_object_eval.py | tee vk_object_eval.txt
"""
import os
import statistics as st
from functools import lru_cache
import numpy as np
import torch
import torch.nn.functional as F
os.environ["DATASET"] = "vkitti2"
import train_joint_v2 as tj

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MAX_D = 80.0
CATS = ["visible", "partly-occluded", "heavily-occluded"]
FAMILIES = {   # family: (reference tag, [(tag, seeds)])
    "A": ("obj5unc", [("base", [0, 1, 2, 3]), ("obj5unc", [0, 1, 2, 3, 4]), ("nov_dmask", [0, 1, 2, 3, 4])]),
    "B": ("da_box", [("da_uniform", [0, 1, 2]), ("da_box", [0, 1, 2]), ("da_dmask", [0, 1, 2])]),
}
if os.environ.get("TAGS_B"):   # e.g. TAGS_B=da_uniform,da_box_all,da_dmask_all,da_mad_all REF_B=da_box_all : Depth Anything only
    FAMILIES = {"B": (os.environ.get("REF_B", "da_box"), [(t, [0, 1, 2]) for t in os.environ["TAGS_B"].split(",")])}
DA_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
DA_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DA_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@lru_cache(maxsize=None)
def textgt(scene, var):
    """{frame: [(l, t, r, b, occ, Z, L)]} for camera 0 from bbox.txt + pose.txt."""
    d = os.path.join(tj.VROOT, scene, var)
    pose = {}
    with open(os.path.join(d, "pose.txt")) as f:
        next(f)
        for line in f:
            p = line.split()
            if int(p[1]) != 0:
                continue
            pose[(int(p[0]), int(p[2]))] = (float(p[15]), float(p[6]))     # camera_space_Z, length
    out = {}
    with open(os.path.join(d, "bbox.txt")) as f:
        next(f)
        for line in f:
            p = line.split()
            fr, cam, tid = int(p[0]), int(p[1]), int(p[2])
            if cam != 0 or (fr, tid) not in pose:
                continue
            l, r, t, b = float(p[3]), float(p[4]), float(p[5]), float(p[6])
            trunc, occ = float(p[8]), float(p[9])
            if trunc > 0.5 or r - l < 8 or b - t < 8:
                continue
            Z, L = pose[(fr, tid)]
            out.setdefault(fr, []).append((l, t, r + 1, b + 1, occ, Z, L, tid))
    return out


INSTANCE = os.environ.get("INSTANCE") == "1"


def instance_map(it):
    import glob
    from PIL import Image
    c = glob.glob(os.path.join(tj.VROOT, it["scene"], it["var"], "frames", "instanceSegmentation", "Camera_0",
                               f"*_{it['frame']:05d}.png"))
    return np.array(Image.open(c[0])).astype(np.int64)


def objects_for(it, gt):
    """Per object: (category, flat indices of its pixels, GT depth there, flat indices of central box region,
    GT median there). Stored as indices, not full masks, to keep memory small."""
    objs = []
    H, W = gt.shape
    flat = gt.ravel()
    inst = instance_map(it) if INSTANCE else None
    for l, t, r, b, occ, Z, L, tid in textgt(it["scene"], it["var"]).get(it["frame"], []):
        if Z <= 0 or Z >= MAX_D:
            continue
        x0, y0, x1, y1 = int(max(0, l)), int(max(0, t)), int(min(W, r)), int(min(H, b))
        if x1 <= x0 or y1 <= y0:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        g = gt[y0:y1, x0:x1]
        if INSTANCE:   # true vehicle pixels (instance PNG value = trackID + 1)
            ok = (g > 1e-3) & (g < MAX_D) & (inst[y0:y1, x0:x1] == tid + 1)
        else:
            ok = (g > 1e-3) & (g < MAX_D) & (np.abs(g - Z) <= max(3.0, 0.6 * L))
        if ok.sum() < 20:
            continue
        im = (ys[ok] * W + xs[ok]).astype(np.int32)
        cw, ch = (x1 - x0) // 4, (y1 - y0) // 4
        gc = gt[y0 + ch:y1 - ch, x0 + cw:x1 - cw]
        yc, xc = np.mgrid[y0 + ch:y1 - ch, x0 + cw:x1 - cw]
        okc = (gc > 1e-3) & (gc < MAX_D)
        if okc.sum() < 5:
            continue
        ic = (yc[okc] * W + xc[okc]).astype(np.int32)
        cat = "visible" if occ >= 0.85 else ("partly-occluded" if occ >= 0.5 else "heavily-occluded")
        objs.append((cat, im, flat[im].astype(np.float32), ic, float(np.median(flat[ic]))))
    return objs


def load_model(fam, tag, seed):
    if fam == "A":
        m = tj.JointNet().to(DEV)
        m.load_state_dict(torch.load(f"models/vkitti2/final_{tag}_s{seed}.pt", map_location=DEV))
    else:
        from transformers import AutoModelForDepthEstimation
        m = AutoModelForDepthEstimation.from_pretrained(DA_ID).to(DEV)
        m.load_state_dict(torch.load(f"models/da_vk/{tag}_s{seed}_last.pt", map_location=DEV))
    return m.eval()


def predict(fam, model, img):
    """img: (3, H0, W0) in [0,1] -> depth (H0, W0) numpy, metres."""
    H0, W0 = img.shape[1:]
    if fam == "A":
        x = F.interpolate(img[None], (tj.IMG_H, tj.IMG_W), mode="bilinear", align_corners=False).to(DEV)
        pd = model((x - tj.MEAN) / tj.STD)[0]
        pd = pd if pd.dim() == 4 else pd[:, None]
    else:
        x = F.interpolate(img[None], (266, 868), mode="bilinear", align_corners=False).to(DEV)
        pd = model(pixel_values=(x - DA_MEAN.to(DEV)) / DA_STD.to(DEV)).predicted_depth[:, None]
    pd = F.interpolate(pd.float(), (H0, W0), mode="bilinear", align_corners=False)[0, 0]
    return np.clip(pd.cpu().numpy(), 1e-3, MAX_D)


def main():
    ds = tj.VKittiJointDataset(tj.VROOT, tj.VAL_SCENES)
    frames = []
    for i in range(len(ds)):
        s = ds[i]
        objs = objects_for(ds.items[i], s["depth"].numpy())
        if objs:
            frames.append((i, objs))
    cats = [o[0] for _, objs in frames for o in objs]
    print(f"{len(frames)} frames with objects, {len(cats)} objects: " +
          ", ".join(f"{c} {cats.count(c)}" for c in CATS), flush=True)
    cats = np.array(cats)

    res = {}
    for fam, (ref, runs) in FAMILIES.items():
        for tag, seeds in runs:
            for sd in seeds:
                try:
                    model = load_model(fam, tag, sd)
                except FileNotFoundError as e:
                    print(f"(missing {e.filename} -- skipping)"); continue
                err, dpred, dtrue = [], [], []
                with torch.no_grad():
                    for i, objs in frames:
                        p = predict(fam, model, ds[i]["image"]).ravel()
                        for cat, im, gm, ic, gmed in objs:
                            err.append(float(np.mean(np.abs(p[im] - gm) / gm)))
                            dpred.append(float(np.median(p[ic]))); dtrue.append(gmed)
                e, dp, dt = map(np.array, (err, dpred, dtrue))
                res[(fam, tag, sd)] = (e, dp, dt)
                de = np.abs(dp - dt)
                print(f"{fam} {tag:10s} s{sd} | " + " | ".join(f"{k} {e[cats == k].mean():.4f}" for k in CATS) +
                      f" | dist MAE {de.mean():.3f} m, rel {np.mean(de / dt):.4f}, within5% {100 * np.mean(de / dt < 0.05):.1f}%",
                      flush=True)
                del model; torch.cuda.empty_cache()

    print("\n=== mean over seeds: per-object AbsRel by visibility | object distance error ===")
    for fam, (ref, runs) in FAMILIES.items():
        for tag, seeds in runs:
            rows = [res[(fam, tag, s)] for s in seeds if (fam, tag, s) in res]
            if not rows:
                continue
            per = " | ".join(f"{k} {st.mean(float(r[0][cats == k].mean()) for r in rows):.4f}" for k in CATS)
            mae = st.mean(float(np.abs(r[1] - r[2]).mean()) for r in rows)
            relv = st.mean(float(np.mean(np.abs(r[1] - r[2]) / r[2])) for r in rows)
            w5 = st.mean(float(100 * np.mean(np.abs(r[1] - r[2]) / r[2] < 0.05)) for r in rows)
            print(f"{fam} {tag:10s} ({len(rows)}) | {per} | dist MAE {mae:.3f} m, rel {relv:.4f}, within5% {w5:.1f}%")

    print("\n=== paired vs reference (same seed, same object): % objects improved | median change ===")
    for fam, (ref, runs) in FAMILIES.items():
        for tag, seeds in runs:
            pairs = [(res[(fam, tag, s)][0], res[(fam, ref, s)][0]) for s in seeds
                     if tag != ref and (fam, tag, s) in res and (fam, ref, s) in res]
            if not pairs:
                continue
            new = np.concatenate([a for a, _ in pairs]); old = np.concatenate([b for _, b in pairs])
            cc = np.concatenate([cats] * len(pairs))
            print(f"{fam} {tag:10s} vs {ref} ({len(pairs)} seeds) | " + " | ".join(
                f"{k} {100 * np.mean(new[cc == k] < old[cc == k]):.1f}% "
                f"{100 * np.median((new[cc == k] - old[cc == k]) / np.maximum(old[cc == k], 1e-6)):+.1f}%" for k in CATS))


if __name__ == "__main__":
    main()
