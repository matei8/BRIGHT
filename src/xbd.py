"""xBD pre-disaster images + building masks, for the auxiliary building head.

xBD (Gupta et al., 2019) is optical only, so it cannot train the damage output; its
pre-disaster images show the same kind of scene as BRIGHT's optical input. Expected layout
(run ``scripts/prepare_xbd.py`` once first, it writes the index):

    <xbd_root>/<set>/images/<name>_pre_disaster.png            RGB, 1024 x 1024
    <xbd_root>/<set>/targets/<name>_pre_disaster_target.png    0 background, 1 building
    <xbd_root>/<set>/index.csv                                 name, event, building_frac

What differs from the BRIGHT loader, and why:
  * Sampling: xBD is dominated by a few rural events. Events are drawn with probability
    ~ sqrt(#tiles), and tiles without buildings are kept at ``EMPTY_WEIGHT``.
  * Crops: up to 10 random windows are tried until one has >= ``MIN_BUILDING`` building pixels
    (else the best one is used). BRIGHT's cat_max_ratio rule rarely fires on 2-class masks.
  * Black borders (no image data) are set to ``ignore_index``.
Flips, rotation, crop size and RGB normalization are the same as for BRIGHT.
"""

from __future__ import annotations

import csv
import os
import random
from collections import Counter

import imageio.v2 as imageio
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from . import transforms as T
from .config import DataConfig
from .utils import seed_worker

EMPTY_WEIGHT = 0.1   # relative sampling weight of tiles without any building
MIN_BUILDING = 0.05  # building fraction a crop should reach


class XbdBuildings(Dataset):
    """Items: (optical (3,H,W) float32 normalized, building mask (H,W) int64 in {0, 1, ignore})."""

    def __init__(self, root, sets, exclude, bright: DataConfig):
        self.cfg, self.sets, self.exclude = bright, tuple(sets), tuple(exclude)
        self.items = []  # (folder, name, event, building_frac)
        known = set()
        for s in self.sets:
            index = os.path.join(root, s, "index.csv")
            if not os.path.isfile(index):
                raise FileNotFoundError(f"{index} not found: check aux.xbd_root / $XBD_DATA_ROOT and run "
                                        f"scripts/prepare_xbd.py --root {root}")
            with open(index, newline="") as f:
                for r in csv.DictReader(f):
                    known.add(r["event"])
                    if r["event"] not in self.exclude:
                        self.items.append((os.path.join(root, s), r["name"], r["event"], float(r["building_frac"])))
        unknown = set(self.exclude) - known
        if unknown:  # a typo here would silently put leaked tiles back in
            raise ValueError(f"aux.xbd_exclude: no such event {sorted(unknown)}; events: {sorted(known)}")
        if not self.items:
            raise ValueError("no xBD tiles selected (aux.xbd_sets / aux.xbd_exclude)")

    def __len__(self):
        return len(self.items)

    def weights(self):
        """Sampling weight per tile: event share ~ sqrt(#tiles), empty tiles down-weighted."""
        n = Counter(it[2] for it in self.items)
        w = np.array([EMPTY_WEIGHT if it[3] == 0 else 1.0 for it in self.items])
        events = np.array([it[2] for it in self.items])
        for e, k in n.items():
            w[events == e] *= np.sqrt(k) / w[events == e].sum()
        return w / w.sum()

    def summary(self):
        n = Counter(it[2] for it in self.items)
        return (f"xBD: {len(self)} pre-disaster tiles, {len(n)} events from {list(self.sets)}, "
                f"excluded {list(self.exclude)}")

    def __getitem__(self, index):
        cfg = self.cfg
        folder, name, _event, _frac = self.items[index]
        img = np.asarray(imageio.imread(os.path.join(folder, "images", name + ".png")))[:, :, :3]
        mask = (np.asarray(imageio.imread(os.path.join(folder, "targets", name + "_target.png"))) > 0).astype(np.uint8)

        img, mask = crop_with_buildings(img, mask, cfg.crop_size)
        mask = np.where(img.any(axis=2), mask, cfg.ignore_index)  # no image data -> no label
        # the BRIGHT transforms take (pre, post, label); the image stands in for both inputs
        img, _, mask = T.random_fliplr(img, img, mask)
        img, _, mask = T.random_flipud(img, img, mask)
        img, _, mask = T.random_rot(img, img, mask)

        img = T.normalize_optical(img, cfg.optical_mean, cfg.optical_std)
        optical = torch.from_numpy(np.ascontiguousarray(np.transpose(img, (2, 0, 1)), np.float32))
        return optical, torch.from_numpy(np.ascontiguousarray(mask, np.int64))


def crop_with_buildings(img, mask, size, tries=10):
    H, W = mask.shape
    if H < size or W < size:
        raise ValueError(f"xBD tile {mask.shape} is smaller than the crop size {size}")
    best, best_frac = (0, 0), -1.0
    for _ in range(tries):
        y, x = random.randrange(H - size + 1), random.randrange(W - size + 1)
        frac = mask[y:y + size, x:x + size].mean()
        if frac > best_frac:
            best, best_frac = (y, x), frac
        if frac >= MIN_BUILDING:
            break
    y, x = best
    return img[y:y + size, x:x + size], mask[y:y + size, x:x + size]


class WeightedEpochSampler(Sampler):
    """Weighted draws with replacement, a function of (seed, epoch) only, so a resumed run sees
    the same xBD tiles as an uninterrupted one."""

    def __init__(self, weights, num_samples, seed):
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.num_samples, self.seed, self.epoch = num_samples, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.num_samples

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed * 100_003 + self.epoch)
        return iter(torch.multinomial(self.weights, self.num_samples, replacement=True, generator=g).tolist())


def build_xbd_loader(dataset, batch_size, steps_per_epoch, seed, num_workers=0, pin_memory=True):
    g = torch.Generator()  # own generator: the BRIGHT sample order stays the same as without xBD
    g.manual_seed(seed + 1)
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory,
                      sampler=WeightedEpochSampler(dataset.weights(), steps_per_epoch * batch_size, seed),
                      drop_last=True, worker_init_fn=seed_worker, generator=g,
                      persistent_workers=num_workers > 0)
