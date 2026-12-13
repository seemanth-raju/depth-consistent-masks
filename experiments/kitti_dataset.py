"""
KITTI joint detection + depth -- PyTorch Dataset + train/val split.

Builds directly on the viewer's readers. Each item is a dict:
    image  : float tensor [3,H,W] in [0,1]
    boxes  : float tensor [N,4]   (x1,y1,x2,y2 in pixels)
    labels : long  tensor [N]     (class ids -- see CLASSES below)
    depth  : float tensor [H,W]   metric depth in metres (0 = no LiDAR / invalid)
    mask   : bool  tensor [H,W]   True where depth is valid  -> use this for a MASKED loss

Two practical facts this handles for you:
  * objects per frame (N) varies  -> custom collate_fn keeps targets as lists
  * KITTI images vary slightly in size -> we keep native size for now and batch as a
    list. For real multi-image batches you'll resize/pad to a common size; we'll add
    that alongside the model. This file's job is just: load the data correctly.

Deps: pip install torch numpy pillow
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True   # tolerate partial/truncated PNG reads instead of crashing

ROOT = Path(__file__).resolve().parent / "kitti" / "training"  # image_2/ label_2/ calib/ velodyne/

# KITTI's real object classes (DontCare and anything else is dropped).
# For the standard benchmark you may later reduce these to Car/Pedestrian/Cyclist.
CLASSES = ["Car", "Van", "Truck", "Pedestrian",
           "Person_sitting", "Cyclist", "Tram", "Misc"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


# ----------------------- low-level readers ------------------------------
def read_labels(path):
    boxes, labels = [], []
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if not f or f[0] not in CLASS_TO_ID:          # skip DontCare / unlisted
            continue
        boxes.append([float(x) for x in f[4:8]])      # x1,y1,x2,y2
        labels.append(CLASS_TO_ID[f[0]])
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    labels = np.asarray(labels, np.int64)
    return boxes, labels


def read_calib(path):
    d = {}
    for line in Path(path).read_text().splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        d[k.strip()] = np.array([float(x) for x in v.split()])
    return d["P2"].reshape(3, 4), d["R0_rect"].reshape(3, 3), d["Tr_velo_to_cam"].reshape(3, 4)


def velodyne_depth(bin_path, P2, R0, Tr, w, h):
    pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)[:, :3]
    pts = pts[pts[:, 0] > 0]
    ph = np.hstack([pts, np.ones((len(pts), 1))])
    rect = (R0 @ (Tr @ ph.T)).T                        # velo -> ref cam -> rectified
    rect_h = np.hstack([rect, np.ones((len(rect), 1))])
    proj = (P2 @ rect_h.T).T                           # -> image plane
    z = proj[:, 2]
    u, v = proj[:, 0] / z, proj[:, 1] / z
    m = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    dmap = np.zeros((h, w), np.float32)
    dmap[v[m].astype(int), u[m].astype(int)] = z[m]
    return dmap


# ----------------------------- Dataset ----------------------------------
class KittiJointDataset(Dataset):
    def __init__(self, root, frame_ids):
        self.root = Path(root)
        self.ids = list(frame_ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        fid = self.ids[i]
        rgb = Image.open(self.root / "image_2" / f"{fid}.png").convert("RGB")
        w, h = rgb.size
        boxes, labels = read_labels(self.root / "label_2" / f"{fid}.txt")
        P2, R0, Tr = read_calib(self.root / "calib" / f"{fid}.txt")
        dmap = velodyne_depth(self.root / "velodyne" / f"{fid}.bin", P2, R0, Tr, w, h)

        image = torch.from_numpy(np.asarray(rgb, np.float32).transpose(2, 0, 1) / 255.0)
        depth = torch.from_numpy(dmap)
        return {
            "frame":  fid,
            "image":  image,
            "boxes":  torch.from_numpy(boxes),
            "labels": torch.from_numpy(labels),
            "depth":  depth,
            "mask":   depth > 0,
        }


def collate_fn(batch):
    """N and image size vary, so keep per-sample tensors in lists."""
    keys = ["frame", "image", "boxes", "labels", "depth", "mask"]
    return {k: [b[k] for b in batch] for k in keys}


# --------------------- deterministic train/val split --------------------
def make_split(root, val_frac=0.2, seed=0, out_dir="."):
    ids = sorted(p.stem for p in (Path(root) / "label_2").glob("*.txt"))
    assert ids, f"No label .txt files under {Path(root).resolve() / 'label_2'} -- check ROOT"
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_val = int(len(ids) * val_frac)
    val, train = sorted(ids[:n_val]), sorted(ids[n_val:])
    Path(out_dir, "train.txt").write_text("\n".join(train))
    Path(out_dir, "val.txt").write_text("\n".join(val))
    print(f"split: {len(train)} train / {len(val)} val  ->  train.txt, val.txt")
    return train, val


def load_split(path):
    return Path(path).read_text().split()


# ----------------------------- self-test --------------------------------
if __name__ == "__main__":
    train_ids, val_ids = make_split(ROOT, val_frac=0.2, seed=0)

    ds = KittiJointDataset(ROOT, train_ids)
    s = ds[0]
    print(f"\none sample ({s['frame']}):")
    print(f"  image  {tuple(s['image'].shape)}  {s['image'].dtype}")
    print(f"  boxes  {tuple(s['boxes'].shape)}   labels {tuple(s['labels'].shape)}")
    print(f"  depth  {tuple(s['depth'].shape)}   valid pixels {int(s['mask'].sum())}")

    loader = DataLoader(ds, batch_size=2, shuffle=True,
                        collate_fn=collate_fn, num_workers=0)
    batch = next(iter(loader))
    print(f"\none batch of {len(batch['image'])}: "
          f"image sizes {[tuple(im.shape) for im in batch['image']]}")
    print("data pipeline OK.")