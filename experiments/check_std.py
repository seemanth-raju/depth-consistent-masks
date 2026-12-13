"""check_std.py - sanity check before the standard-split runs. Run in the repository root."""
from pathlib import Path
from kitti_dataset import ROOT, KittiJointDataset, load_split
root = Path(ROOT)
print("KITTI root:", root.resolve())
for sub in ("image_2", "label_2", "calib", "velodyne"):
    n = len(list((root / sub).glob("*"))) if (root / sub).exists() else 0
    print(f"  {sub:9s} {n} files")
tr, va = load_split("train.txt"), load_split("val.txt")
print(f"split: {len(tr)} train / {len(va)} val, overlap {len(set(tr) & set(va))}")
missing = [i for i in tr + va if not (root / "image_2" / f"{i}.png").exists() or not (root / "label_2" / f"{i}.txt").exists()]
print("frames missing image or label:", missing[:10], f"({len(missing)})")
ds = KittiJointDataset(ROOT, va[:3])
s = ds[0]
print("sample ok:", s["image"].shape, s["depth"].shape, "boxes", tuple(s["boxes"].shape))
print("ALL GOOD" if not missing and len(tr) == 3711 and len(va) == 3769 else "CHECK THE LINES ABOVE")
