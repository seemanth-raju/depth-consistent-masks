"""audit_split.py - KITTI split independence. Run in the repository root.
1) standard (3DOP) split: are any raw drives shared between train and val?
2) development split (splits/dev_train.txt, dev_val.txt) vs standard split: frame overlap."""
from pathlib import Path
M = Path("kitti/mapping")   # KITTI object devkit mapping files (train_mapping.txt, train_rand.txt)
rand = [int(x) for x in (M / "train_rand.txt").read_text().replace("\n", "").split(",") if x.strip()]
maps = [l.split() for l in (M / "train_mapping.txt").read_text().splitlines() if l.strip()]
drive = {f"{i:06d}": maps[r - 1][1] for i, r in enumerate(rand)}
ld = lambda p: set(Path(p).read_text().split())
st_tr, st_va = ld("train.txt"), ld("val.txt")
dv_tr, dv_va = ld("splits/dev_train.txt"), ld("splits/dev_val.txt")
d_tr, d_va = {drive[f] for f in st_tr}, {drive[f] for f in st_va}
shared = d_tr & d_va
print(f"standard split: {len(st_tr)} train / {len(st_va)} val frames, {len(d_tr)} / {len(d_va)} drives")
print(f"  drives in both: {len(shared)}; val frames from shared drives: {sum(drive[f] in shared for f in st_va)}")
dd_tr, dd_va = {drive[f] for f in dv_tr}, {drive[f] for f in dv_va}
print(f"development split: {len(dv_tr)} train / {len(dv_va)} val frames; drives shared within dev split: {len(dd_tr & dd_va)}")
print(f"  standard-val frames in dev TRAIN: {len(st_va & dv_tr)} ({100*len(st_va & dv_tr)/len(st_va):.1f}% of std val)")
print(f"  standard-val frames in dev VAL:   {len(st_va & dv_va)} ({100*len(st_va & dv_va)/len(st_va):.1f}% of std val)")
print(f"  standard-train frames in dev VAL: {len(st_tr & dv_va)}")
