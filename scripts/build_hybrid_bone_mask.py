"""Build the web volume mask: TotalSegmentator AI bones + threshold limb detail.

The TotalSegmentator `total` task covers the skull, spine, ribs, sternum, pelvis,
humerus and femur but not the distal appendicular bones.  The existing 120 HU
threshold mask still contains the complete arms/legs (including hands and feet),
but also a few isolated high-density calcifications.  We keep threshold
components that are supported by an AI bone label, plus components close to the
AI humerus/femur (distal limbs).  Unsupported isolated components are dropped.

Outputs:
  web/data/bone_mask.bin      (D,H,W) uint8, same layout as volume.bin
  data/dl/hybrid_mask_320.npy (z,y,x) uint8
  data/dl/preview/*.png       comparison previews
"""
from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "web/data/meta.json"
SEG = ROOT / "data/dl/seg_total.nii.gz"
VOLUME = ROOT / "web/data/volume.bin"
OUT_PREVIEW = ROOT / "data/dl/preview"

BONE_LABELS = [25] + list(range(26, 51)) + [69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 91] + list(range(92, 117))
LIMB_LABELS = [69, 70, 75, 76]  # humerus L/R, femur L/R
DISTANCE_TO_LIMB_MM = 35.0


def main() -> None:
    meta = json.loads(META.read_text(encoding="utf-8"))
    W, H, D = meta["volume"]["dims"]
    lo, hi = meta["volume"]["window_hu"]
    vol = np.fromfile(VOLUME, dtype=np.uint8).reshape(D, H, W)
    hu = vol.astype(np.float32) * ((hi - lo) / 255.0) + lo
    voxel_mm = (meta["volume"]["spacing_mm"][1], meta["volume"]["spacing_mm"][0], meta["volume"]["spacing_mm"][2])

    # Threshold bone mask at the web volume grid, using the same strong-bone policy
    # as the existing reconstruction.
    thresh = hu > 120.0
    high = hu > 600.0
    comp_labels, n_comp = ndimage.label(thresh, structure=np.ones((3, 3, 3), dtype=bool))
    sizes = np.bincount(comp_labels.ravel())
    high_counts = np.bincount(comp_labels[high], minlength=n_comp + 1)
    keep_comp = (high_counts >= 1) & (sizes >= 200)
    keep_comp[0] = False
    threshold_mask = keep_comp[comp_labels]
    print(f"threshold: {n_comp} components, {int(keep_comp.sum())} kept, {int(threshold_mask.sum())} voxels")

    # AI bone labels resampled to the 320 grid, then reordered to (z,y,x).
    seg = nib.load(SEG)
    labels = np.asanyarray(seg.dataobj)
    if labels.ndim == 4:
        labels = labels[..., 0]
    ai = ndimage.zoom(
        labels.astype(np.uint8),
        (W / labels.shape[0], H / labels.shape[1], 1.0),
        order=0,
        prefilter=False,
    )
    ai = ai.transpose(2, 1, 0)
    ai_bone_all = np.isin(ai, BONE_LABELS)
    ai_bone = ai_bone_all & threshold_mask
    print(f"AI bone labels present: {len(set(np.unique(ai).tolist()) & set(BONE_LABELS))}/{len(BONE_LABELS)}")

    # Distance to AI humerus/femur, in millimetres.
    limb = np.isin(ai, LIMB_LABELS)
    dist_mm = ndimage.distance_transform_edt(~limb, sampling=voxel_mm)

    keep_ids: list[int] = []
    for cid in range(1, n_comp + 1):
        if not keep_comp[cid]:
            continue
        m = comp_labels == cid
        overlap = int((m & ai_bone).sum())
        min_dist = float(dist_mm[m].min())
        z, y, x = np.where(m)
        reason = "AI-overlap" if overlap >= 20 else ("near-limb" if min_dist <= DISTANCE_TO_LIMB_MM else "drop")
        print(
            f"  comp {cid}: size {int(sizes[cid])}, AI overlap {overlap}, "
            f"min dist {min_dist:.1f} mm, z {z.min()}-{z.max()}, x {x.min()}-{x.max()} -> {reason}"
        )
        if overlap >= 20 or min_dist <= DISTANCE_TO_LIMB_MM:
            keep_ids.append(cid)

    # Start from every AI bone label (the AI can recover bones that are weak or
    # partially missing in the 320 threshold mask), then add the supported
    # threshold components for rib/limb edge detail and the distal limbs.
    hybrid = ai_bone_all.copy()
    for cid in keep_ids:
        hybrid |= comp_labels == cid
    print(f"hybrid mask: {int(hybrid.sum())} voxels, kept threshold components {keep_ids}")

    # Fill small cortical gaps and enclosed cavities.  The 320 grid is coarse
    # (~1.5 mm / 2 mm), so a 2-voxel closing bridges the breaks seen when the
    # 120 HU threshold mesh is zoomed.  Check that it does not merge adjacent
    # ribs: the rib cage remains visually separated in the generated mesh.
    hybrid = ndimage.binary_closing(hybrid, structure=np.ones((3, 3, 3), dtype=bool), iterations=2)
    hybrid = ndimage.binary_fill_holes(hybrid)
    print(f"after closing(2)+fill_holes: {int(hybrid.sum())} voxels")

    OUT_PREVIEW.mkdir(parents=True, exist_ok=True)
    hybrid.astype(np.uint8).tofile(ROOT / "web/data/bone_mask.bin")
    np.save(ROOT / "data/dl/hybrid_mask_320.npy", hybrid.astype(np.uint8))

    # Coronal / sagittal MIP previews.
    def mip_png(m: np.ndarray, name: str, max_size=(1500, 700)) -> None:
        # m axes are (z,y,x); project over y -> (z,x)
        arr = (m.max(axis=1).T[::-1] * 255).astype(np.uint8)
        Image.fromarray(arr).resize(max_size).save(OUT_PREVIEW / name)

    mip_png(hybrid, "mip_hybrid.png")
    mip_png(ai_bone, "mip_ai_thresholded.png")

    # Axial overlays: AI+threshold hybrid in red, removed (unsupported) in cyan.
    removed = threshold_mask & ~hybrid
    for k in (760, 650, 550, 430):
        sl = vol[k].astype(np.float32) * ((hi - lo) / 255.0) + lo
        g = np.clip((sl + 450.0) / 1500.0 * 255.0, 0, 255).astype(np.uint8)
        rgb = np.stack([g, g, g], axis=-1)
        rgb[removed[k]] = (0, 220, 255)
        rgb[hybrid[k]] = (255, 40, 40)
        Image.fromarray(rgb).save(OUT_PREVIEW / f"hybrid_overlay_{k}.png")

    meta["bone_mask"] = {
        "file": "bone_mask.bin",
        "dims": [W, H, D],
        "bytes": int(hybrid.size),
        "method": "TotalSegmentator total-fast (AI bone labels) + threshold 120 HU detail; appendicular parts supported by proximity to AI humerus/femur; isolated high-density calcifications removed; 2-voxel closing + hole fill",
        "ai_model": "TotalSegmentator 2.18.0, task total, --fast (3 mm model)",
        "appendicular": "threshold 120 HU (hands, feet, lower legs; appendicular_bones task requires a license)",
        "kept_threshold_components": keep_ids,
    }
    META.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote web/data/bone_mask.bin and updated meta.json")


if __name__ == "__main__":
    main()
