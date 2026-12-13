import random
import torch
from .vkitti2_data import build_index, load_sample, VARIATIONS


class VKittiJointDataset:
    """Same interface as KittiJointDataset, at original resolution (375x1242)."""
    def __init__(self, root, scenes, variations=VARIATIONS):
        self.items = build_index(root, scenes, variations)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        for _try in range(20):
            try:
                img, depth, valid, boxes, labels = load_sample(self.items[i], size=(375, 1242))
                break
            except OSError as e:
                print('skipping unreadable frame:', e, flush=True)
                i = random.randrange(len(self.items))
        return dict(image=torch.from_numpy(img).permute(2, 0, 1).float() / 255.0,
                    depth=torch.from_numpy(depth),
                    boxes=torch.from_numpy(boxes),
                    labels=torch.from_numpy(labels))
