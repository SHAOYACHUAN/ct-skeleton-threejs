"""Analyze AI bone labels against the threshold mask to plan a hybrid volume mask.

The TotalSegmentator `total` model covers skull, spine, ribs, sternum, pelvis,
humerus and femur, but not the distal appendicular bones. This script compares
its result with the existing 120 HU threshold mask (at the 320x320x975 volume
grid) so the missing forearms/hands/lower legs can be added without bringing back
abdominal calcifications.
"""
from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/dl/preview"
OUT.mkdir(parents=True, exist_ok=True)

meta = json.loads((ROOT / "web/data/meta.json").read_text(encoding="utf-8"))
W, H, D = meta["volume"]["dims"]
lo, hi = meta["volume"]["window_hu"]
vol = np.fromfile(ROOT / "web/data/volume.bin", dtype=np.uint8).reshape(D, H, W)
hu = vol.astype(np.float32) * ((hi - lo) / 255.0) + lo
print("volume", vol.shape, "HU range", float(hu.min()), float(hu.max()))

mask = hu > 120.0
high = hu > 600.0
lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
sizes = np.bincount(lab.ravel())
highc = np.bincount(lab[high], minlength=n + 1)
keep = (highc >= 1) & (sizes >= 200)
keep[0] = False
thr = keep[lab]
print("threshold components", n, "kept", int(keep.sum()), "voxels", int(thr.sum()))

# AI labels, resampled to the 320 grid and re-ordered to (z,y,x)
seg = nib.load(ROOT / "data/dl/seg_total.nii.gz")
labels = np.asanyarray(seg.dataobj)
if labels.ndim == 4:
    labels = labels[..., 0]
ai = ndimage.zoom(labels.astype(np.uint8), (W / labels.shape[0], H / labels.shape[1], 1.0), order=0, prefilter=False)
ai = ai.transpose(2, 1, 0)
print("AI resampled", ai.shape, "unique", len(np.unique(ai)))

BONE = [25] + list(range(26, 51)) + [69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 91] + list(range(92, 117))
ai_bone = np.isin(ai, BONE)
limb_labels = {69: "humerus_L", 70: "humerus_R", 75: "femur_L", 76: "femur_R"}

# Check alignment against the web volume: red = AI bone on slice 760
sl = vol[760].astype(np.float32) * ((hi - lo) / 255.0) + lo
g = np.clip((sl + 450.0) / 1500.0 * 255.0, 0, 255).astype(np.uint8)
rgb = np.stack([g, g, g], axis=-1)
rgb[ai_bone[760]] = (255, 40, 40)
Image.fromarray(rgb).save(OUT / "web_overlay_ai_760.png")
Image.fromarray(thr[760].astype(np.uint8) * 255).resize((640, 640)).save(OUT / "web_thr_760.png")

# Difference MIP and a raw-threshold MIP
cor_ai = ai_bone.max(axis=1)
cor_thr = thr.max(axis=1)
rgbm = np.zeros((H, D, 3), dtype=np.uint8)
rgbm[..., 0] = np.where(cor_ai.T[::-1].T > 0, 255, 0) if False else 0
# simpler: use (x=cols, z=slices) view -> transpose to (z,x)
def to_img(m):
    return (m.T[::-1] * 255).astype(np.uint8)
Image.fromarray(to_img(cor_ai)).resize((1500, 700)).save(OUT / "mip_ai.png")
Image.fromarray(to_img(cor_thr)).resize((1500, 700)).save(OUT / "mip_thr.png")

# List the largest raw threshold components and their overlap with AI limb labels
order = np.argsort(sizes)[::-1]
print("top components (raw label, size, zbbox/ybbox/xbbox, AI humerus/femur overlap):")
for cid in order[:20]:
    if cid == 0:
        continue
    zz, yy, xx = np.where(lab == cid)
    bbox = f"z {zz.min()}-{zz.max()} y {yy.min()}-{yy.max()} x {xx.min()}-{xx.max()}"
    ov = {name: int((ai[zz, yy, xx] == lid).sum()) for lid, name in limb_labels.items()}
    print(int(cid), int(sizes[cid]), bbox, "high>600", int(highc[cid]), "limb ov", ov)

np.save(ROOT / "data/dl/threshold_mask_320.npy", thr.astype(np.uint8))
np.save(ROOT / "data/dl/ai_mask_320.npy", ai_bone.astype(np.uint8))
np.save(ROOT / "data/dl/ai_labels_320.npy", ai.astype(np.uint8))
print("saved threshold/ai masks at 320")
