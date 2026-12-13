"""vkitti2_data.py - Virtual KITTI 2 loader: RGB + metric depth + 2D vehicle boxes."""
import os
import sys
import numpy as np
import cv2
import time


def _imread(path, flags=cv2.IMREAD_COLOR, tries=6):
    """cv2.imread that retries (transient open failures) and names the file if it keeps failing."""
    for k in range(tries):
        a = cv2.imread(path, flags)
        if a is not None:
            return a
        time.sleep(0.3 * (k + 1))
    raise IOError("cannot read " + path)


SCENES = ["Scene01", "Scene02", "Scene06", "Scene18", "Scene20"]
VARIATIONS = ["15-deg-left", "15-deg-right", "30-deg-left", "30-deg-right",
              "clone", "fog", "morning", "overcast", "rain", "sunset"]
CLASSES = {"Car": 0, "Van": 1}          # bbox.txt only covers vehicles
SKY = 65535                              # far-plane clip value (655.35 m) = sky


def read_info(path):
    out = {}
    with open(path) as f:
        next(f)
        for line in f:
            p = line.split()
            if len(p) >= 2:
                out[int(p[0])] = p[1]
    return out


def read_bboxes(path, info, camera=0, max_trunc=0.5, min_occ=0.5, min_size=8):
    boxes = {}
    with open(path) as f:
        next(f)
        for line in f:
            p = line.split()
            if len(p) < 11:
                continue
            frame, cam, tid = int(p[0]), int(p[1]), int(p[2])
            if cam != camera:
                continue
            l, r, t, b = map(float, p[3:7])
            trunc, occ = float(p[8]), float(p[9])
            cls = CLASSES.get(info.get(tid))
            if cls is None or trunc > max_trunc or occ < min_occ:
                continue
            if (r - l) < min_size or (b - t) < min_size:
                continue
            boxes.setdefault(frame, []).append((l, t, r + 1, b + 1, cls))
    return boxes


def build_index(root, scenes, variations=VARIATIONS, camera=0, **bbox_kw):
    items = []
    for s in scenes:
        for v in variations:
            d = os.path.join(root, s, v)
            if not os.path.isdir(d):
                print("missing folder:", d)
                continue
            info = read_info(os.path.join(d, "info.txt"))
            bb = read_bboxes(os.path.join(d, "bbox.txt"), info, camera, **bbox_kw)
            rgb_dir = os.path.join(d, "frames", "rgb", f"Camera_{camera}")
            n = len([f for f in os.listdir(rgb_dir) if f.endswith(".jpg")])
            for fr in range(n):
                items.append(dict(
                    scene=s, var=v, frame=fr,
                    rgb=os.path.join(rgb_dir, f"rgb_{fr:05d}.jpg"),
                    depth=os.path.join(d, "frames", "depth", f"Camera_{camera}", f"depth_{fr:05d}.png"),
                    boxes=bb.get(fr, [])))
    return items


def load_sample(it, size=(256, 832), max_depth=80.0):
    img = cv2.cvtColor(_imread(it["rgb"]), cv2.COLOR_BGR2RGB)
    d = _imread(it["depth"], cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH).astype(np.float32)
    H0, W0 = img.shape[:2]
    valid = (d > 0) & (d < SKY)
    depth = d / 100.0
    valid &= depth <= max_depth
    depth[~valid] = 0.0
    H, W = size
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
    valid = cv2.resize(valid.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    boxes = np.array([b[:4] for b in it["boxes"]], np.float32).reshape(-1, 4)
    labels = np.array([b[4] for b in it["boxes"]], np.int64)
    boxes[:, [0, 2]] *= W / W0
    boxes[:, [1, 3]] *= H / H0
    return img, depth, valid, boxes, labels


try:
    import torch
    from torch.utils.data import Dataset

    class VKitti2(Dataset):
        def __init__(self, root, scenes, variations=VARIATIONS, size=(256, 832), **kw):
            self.items = build_index(root, scenes, variations, **kw)
            self.size = size

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            it = self.items[i]
            img, depth, valid, boxes, labels = load_sample(it, self.size)
            return dict(image=torch.from_numpy(img).permute(2, 0, 1).float() / 255.0,
                        depth=torch.from_numpy(depth)[None],
                        valid=torch.from_numpy(valid)[None],
                        boxes=torch.from_numpy(boxes), labels=torch.from_numpy(labels),
                        scene=it["scene"], var=it["var"], frame=it["frame"])
except ImportError:
    pass


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    items = build_index(root, SCENES)
    print("total images (left camera, all variations):", len(items))
    for s in SCENES:
        n = [i for i in items if i["scene"] == s]
        nb = sum(len(i["boxes"]) for i in n)
        print(f"{s}: {len(n)} images, {nb} boxes after filtering")
    rng = np.random.default_rng(0)
    for k in rng.choice(len(items), size=min(5, len(items)), replace=False):
        it = items[k]
        img, depth, valid, boxes, labels = load_sample(it)
        print(it["scene"], it["var"], it["frame"], "| img", img.shape,
              "| depth m min/max", depth[valid].min() if valid.any() else None,
              depth.max(), "| valid %", round(valid.mean() * 100, 1),
              "| boxes", len(boxes))
