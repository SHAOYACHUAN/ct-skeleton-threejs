"""Download a single whole-body CT series from TCIA's FDG-PET-CT-Lesions collection.

Source: TCIA / NCI Imaging Data Commons, collection `fdg_pet_ct_lesions`
(FDG-PET-CT-Lesions / autoPET, Hepp & Gatidis 2022, DOI 10.7937/gkr0-xv29,
CC BY 4.0). The examinations were acquired 2014-2018 on a Siemens Biograph mCT.

Chosen series: patient PETCT_f24f3ce1da (53Y, M), "GK p.v.2"
  - 1983 axial slices, 512x512, pixel spacing 0.9453125 mm
  - slice spacing 1.0 mm (slice thickness 2.0 mm), z range about -430..1552 mm

The script lists the S3 objects, reads every DICOM header (HTTP Range),
caches headers.json, then downloads the selected slices.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pydicom

BASE = "https://idc-open-data.s3.amazonaws.com"
FOLDER = "9e12d48b-ff55-42b3-a7cc-cee793c8ec8e"
SERIES_UID = "1.3.6.1.4.1.14519.5.2.1.254315637507422859837126700208286428878"
SERIES_DESC = "GK p.v.2"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def http_get(url: str, timeout: float = 120, byte_range: tuple[int, int] | None = None) -> bytes:
    headers = {"User-Agent": "wholebody-ct-downloader/1.0"}
    if byte_range:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def list_keys() -> list[str]:
    keys: list[str] = []
    token = None
    while True:
        url = f"{BASE}/?list-type=2&prefix={FOLDER}/&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token, safe="")
        root = ET.fromstring(http_get(url, timeout=60))
        keys += [c.find("s3:Key", NS).text for c in root.findall("s3:Contents", NS)]
        token = root.findtext("s3:NextContinuationToken", namespaces=NS)
        if not token:
            break
    return keys


def read_header(key: str) -> dict:
    for attempt in range(5):
        try:
            raw = http_get(f"{BASE}/{key}", byte_range=(0, 16383))
            ds = pydicom.dcmread(io.BytesIO(raw), stop_before_pixels=True, force=True)
            return {
                "key": key,
                "z": float(ds.ImagePositionPatient[2]),
                "instance": int(ds.InstanceNumber),
                "rows": int(ds.Rows),
                "cols": int(ds.Columns),
                "pixel_spacing": [float(x) for x in ds.PixelSpacing],
                "slice_thickness": float(getattr(ds, "SliceThickness", 0) or 0),
                "sop_uid": str(ds.SOPInstanceUID),
            }
        except Exception:  # noqa: BLE001
            if attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def download_file(key: str, dest: Path) -> int:
    if dest.exists() and dest.stat().st_size > 100_000:
        return dest.stat().st_size
    for attempt in range(5):
        try:
            raw = http_get(f"{BASE}/{key}")
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(raw)
            tmp.replace(dest)
            return len(raw)
        except Exception:  # noqa: BLE001
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=1, help="keep every Nth slice (1 = all 1983)")
    ap.add_argument("--out", default="data/fdg_ct")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--probe", type=int, default=0,
                    help="only download N evenly spaced slices (for a quick look); 0 = normal mode")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    headers_path = out / "headers.json"
    if headers_path.exists():
        headers = json.loads(headers_path.read_text(encoding="utf-8"))
        print(f"loaded {len(headers)} cached headers", flush=True)
    else:
        keys = list_keys()
        print(f"listed {len(keys)} objects; reading headers ...", flush=True)
        with cf.ThreadPoolExecutor(args.workers) as ex:
            headers = list(ex.map(read_header, keys))
        headers.sort(key=lambda h: h["z"])
        headers_path.write_text(json.dumps(headers, indent=1), encoding="utf-8")
        print(f"headers cached in {time.time() - t0:.0f}s", flush=True)
    headers.sort(key=lambda h: h["z"])
    zs = [h["z"] for h in headers]
    import numpy as np

    dz = float(np.median(np.diff(zs)))
    print(
        f"z {zs[0]:.2f}..{zs[-1]:.2f} mm, median spacing {dz:.4f} mm, "
        f"{headers[0]['rows']}x{headers[0]['cols']} px, pixel spacing {headers[0]['pixel_spacing']} mm",
        flush=True,
    )

    selected = headers[:: args.step]
    if args.probe:
        n = args.probe
        selected = [headers[round(i * (len(headers) - 1) / max(1, n - 1))] for i in range(n)]

    jobs = []
    for i, h in enumerate(selected):
        dest = out / f"fdg_ct_{i:04d}.dcm"
        jobs.append((h, dest))

    print(f"downloading {len(jobs)} slices ...", flush=True)
    done = 0
    total_bytes = 0
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(download_file, h["key"], dest): (h, dest) for h, dest in jobs}
        for fut in cf.as_completed(futs):
            h, dest = futs[fut]
            total_bytes += fut.result()
            done += 1
            if done % 50 == 0 or done == len(jobs):
                el = time.time() - t0
                print(
                    f"  {done}/{len(jobs)} slices, {total_bytes / 1048576:.0f} MB, "
                    f"{total_bytes / 1024 / max(el, 1e-6):.0f} KB/s aggregate",
                    flush=True,
                )

    manifest = {
        "source": {
            "project": "TCIA FDG-PET-CT-Lesions (autoPET), whole-body FDG-PET/CT",
            "collection": "fdg_pet_ct_lesions (Imaging Data Commons / IDC)",
            "series_description": SERIES_DESC,
            "series_instance_uid": SERIES_UID,
            "s3_folder": FOLDER,
            "license": "CC BY 4.0 (TCIA; DOI 10.7937/gkr0-xv29)",
            "source_doi": "10.7937/gkr0-xv29",
            "url": "https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/",
            "acquisition": "2014-2018, University Hospital Tubingen, Siemens Biograph mCT",
            "citation": "Hepp T, Gatidis S. A whole-body FDG-PET/CT dataset with manually annotated tumor lesions (FDG-PET-CT-Lesions) [Dataset]. The Cancer Imaging Archive, 2022.",
        },
        "patient": {"id": "PETCT_f24f3ce1da", "age": "053Y", "sex": "M",
                    "study_description": "PET-CT (Ganzkoerper primaer mit KM)"},
        "grid": {
            "rows": headers[0]["rows"],
            "cols": headers[0]["cols"],
            "pixel_spacing_mm": headers[0]["pixel_spacing"],
            "slice_thickness_mm": headers[0]["slice_thickness"],
            "slice_spacing_mm": dz,
            "slice_step": args.step,
        },
        "frames": [
            {"file": dest.name, "source_key": h["key"], "z_mm": h["z"],
             "instance": h["instance"], "sop_instance_uid": h["sop_uid"]}
            for h, dest in jobs
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s; manifest: {out / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
