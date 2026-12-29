"""Convert the downloaded CPTAC-SAR DICOM series to a NIfTI file for TotalSegmentator.

Uses SimpleITK so the DICOM orientation/spacing/rescale are handled properly.
Run with a Python environment that has SimpleITK installed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import SimpleITK as sitk


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dicom", default="data/cptac_ct")
    ap.add_argument("--out", default="data/dl/cptac_ct.nii.gz")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    reader = sitk.ImageSeriesReader()
    names = reader.GetGDCMSeriesFileNames(args.dicom)
    if not names:
        # fall back to every .dcm file; the folder contains exactly one series
        names = sorted(str(p) for p in Path(args.dicom).glob("*.dcm"))
    print(f"{len(names)} DICOM files", flush=True)
    reader.SetFileNames(names)
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()
    img = reader.Execute()

    print(
        f"size={img.GetSize()} spacing={img.GetSpacing()} "
        f"origin={img.GetOrigin()} direction={img.GetDirection()}",
        flush=True,
    )
    sitk.WriteImage(img, str(out), True)
    print(f"wrote {out} ({out.stat().st_size / 1048576:.1f} MB)")


if __name__ == "__main__":
    main()
