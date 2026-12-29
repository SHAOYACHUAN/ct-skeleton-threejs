"""Build the AI bone mask and preview images from a TotalSegmentator result.

Input : data/dl/seg_total.nii.gz (multilabel `total` / `total_v3` task output)
Output: data/dl/bone_mask_total.nii.gz, data/dl/bone_mask_total.npy,
        data/dl/preview/*.png, data/dl/bone_mask_report.txt

Run with an environment that has nibabel, numpy and Pillow,
for example:  .venv_dl\\Scripts\\python.exe scripts\\build_dl_bone_mask.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

# TotalSegmentator `total` class indices that are true bone.
# Label 117 is costal_cartilages and is intentionally excluded.
BONE_LABELS = (
    [25]
    + list(range(26, 51))  # sacrum, vertebrae S1..C1
    + [69, 70, 71, 72, 73, 74, 75, 76, 77, 78]  # humerus, scapula, clavicle, femur, hip
    + [91]  # skull
    + list(range(92, 117))  # ribs + sternum
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="data/dl/seg_total.nii.gz")
    ap.add_argument("--ct", default="data/dl/cptac_ct.nii.gz")
    ap.add_argument("--outdir", default="data/dl")
    ap.add_argument("--slices", default="760,650,550,430,300")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    preview = outdir / "preview"
    preview.mkdir(parents=True, exist_ok=True)

    img = nib.load(args.seg)
    labels = np.asanyarray(img.dataobj)
    if labels.ndim == 4:
        labels = labels[..., 0]
    print("segmentation", labels.shape, img.header.get_zooms(), flush=True)

    present = sorted(set(np.unique(labels).tolist()) & set(BONE_LABELS))
    missing = sorted(set(BONE_LABELS) - set(present))
    mask = np.isin(labels, BONE_LABELS)
    print(f"bone labels present {len(present)}/{len(BONE_LABELS)}, missing {missing}", flush=True)
    print(f"bone voxels {int(mask.sum())}", flush=True)

    nib.save(nib.Nifti1Image(mask.astype(np.uint8), img.affine), outdir / "bone_mask_total.nii.gz")
    np.save(outdir / "bone_mask_total.npy", mask.transpose(2, 1, 0).astype(np.uint8))

    # coronal MIP: array axes are (x=col, y=row, z=slice)
    mip = mask.max(axis=1)
    arr = (mip.T[::-1] * 255).astype(np.uint8)
    Image.fromarray(arr).resize((1500, 700)).save(preview / "bone_mip_coronal.png")

    ct = nib.load(args.ct)
    raw = np.asanyarray(ct.dataobj)
    slices = [int(s) for s in args.slices.split(",") if s.strip()]
    for k in slices:
        if not 0 <= k < raw.shape[2]:
            print(f"skip slice {k}: out of range", flush=True)
            continue
        sl = raw[:, :, k].T.astype(np.float32)
        g = np.clip((sl + 450.0) / 1500.0 * 255.0, 0, 255).astype(np.uint8)
        rgb = np.stack([g, g, g], axis=-1)
        mk = mask[:, :, k].T
        rgb[mk] = (255, 40, 40)
        Image.fromarray(rgb).save(preview / f"overlay_ai_{k}.png")
        print(f"overlay_{k}: {int(mk.sum())} bone pixels", flush=True)

    report = [
        f"segmentation shape: {labels.shape}",
        f"zooms: {img.header.get_zooms()}",
        f"bone labels present: {len(present)}/{len(BONE_LABELS)}",
        f"bone labels missing: {missing}",
        f"bone voxels: {int(mask.sum())}",
        f"bone fraction: {float(mask.mean()):.6f}",
    ]
    (outdir / "bone_mask_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("wrote", outdir / "bone_mask_total.nii.gz", flush=True)


if __name__ == "__main__":
    main()
