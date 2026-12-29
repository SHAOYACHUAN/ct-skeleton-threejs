"""Download a subsampled Visible Human Project (male) whole-body CT series.

Source: NLM Visible Human Project, "VHP-M Frozen Whole-body CT stitched from 3
series, 0.9375 mm, single-frame" (IDC collection nlm_visible_human_project).
The original NLM Visible Human Project data are public domain; this IDC-derived
series is listed with a CC BY 4.0 license (DOI 10.5281/zenodo.24544425) and is
served anonymously from the IDC open-data S3 bucket. Please credit NLM / IDC.

Geometry note: the original VHP male CT was acquired at 1 mm slice intervals
(1877 slices). The "0.9375 mm" in the IDC series description is the in-plane
pixel spacing; ImagePositionPatient and SliceThickness both give 1 mm per
original slice (2 mm after sampling every second slice).

The script:
  1. lists the 1877 DICOM objects in the series folder;
  2. reads just the DICOM header of every object (HTTP Range) to learn its
     slice position;
  3. keeps every `--step`-th slice, downloads it, and writes a manifest.

Re-runs skip already-downloaded files.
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
FOLDER = "c9840c32-5e0b-4694-aa8a-14a97f660f42"  # VHP-M whole-body CT, 0.9375 mm
SERIES_UID = "1.2.826.0.1.3680043.8.498.93819375994520101091299757892432568758"
SERIES_DESC = "Whole-body CT stitched from 3 series, 0.9375 mm, single-frame"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def http_get(url: str, timeout: float = 120, byte_range: tuple[int, int] | None = None) -> bytes:
    headers = {"User-Agent": "vhp-ct-downloader/1.0"}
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
    for attempt in range(4):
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
                "slice_thickness": float(getattr(ds, "SliceThickness", 0)),
                "sop_uid": str(ds.SOPInstanceUID),
            }
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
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
    ap.add_argument("--step", type=int, default=2, help="keep every Nth slice (1 = all 1877)")
    ap.add_argument("--out", default="data/dicom", help="output folder for DICOM slices")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    keys = list_keys()
    print(f"listed {len(keys)} objects", flush=True)

    print("reading headers ...", flush=True)
    with cf.ThreadPoolExecutor(args.workers) as ex:
        headers = list(ex.map(read_header, keys))
    headers.sort(key=lambda h: h["z"])
    zs = [h["z"] for h in headers]
    gaps = [b - a for a, b in zip(zs, zs[1:])]
    print(
        f"z range {zs[0]:.3f} .. {zs[-1]:.3f} mm, "
        f"median slice spacing {sorted(gaps)[len(gaps)//2]:.4f} mm (original series), "
        f"rows/cols {headers[0]['rows']}x{headers[0]['cols']}, "
        f"pixel spacing {headers[0]['pixel_spacing']} mm",
        flush=True,
    )

    selected = headers[:: args.step]
    if selected[-1] is not headers[-1] and headers[-1] not in selected:
        selected.append(headers[-1])

    jobs = []
    for i, h in enumerate(selected):
        dest = out / f"vhp_m_ct_{i:04d}.dcm"
        jobs.append((h, dest))

    print(f"downloading {len(jobs)} slices ({len(jobs) * 579 / 1024:.0f} MB approx) ...", flush=True)
    done = 0
    total_bytes = 0
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(download_file, h["key"], dest): (h, dest) for h, dest in jobs}
        for fut in cf.as_completed(futs):
            h, dest = futs[fut]
            size = fut.result()
            total_bytes += size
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
            "project": "NLM Visible Human Project (male, VHP-M)",
            "collection": "nlm_visible_human_project (Imaging Data Commons / IDC)",
            "series_description": SERIES_DESC,
            "series_instance_uid": SERIES_UID,
            "s3_folder": FOLDER,
            "license": "CC BY 4.0 (IDC series metadata; DOI 10.5281/zenodo.24544425); "
                       "original NLM Visible Human Project data are public domain",
            "source_doi": "10.5281/zenodo.24544425",
            "url": "https://www.nlm.nih.gov/research/visible/visible_human.html",
        },
        "patient": {"id": "VHP-M", "sex": "M", "age": "039Y"},
        "grid": {
            "rows": headers[0]["rows"],
            "cols": headers[0]["cols"],
            "pixel_spacing_mm": headers[0]["pixel_spacing"],
            "slice_step": args.step,
        },
        "frames": [
            {
                "file": dest.name,
                "source_key": h["key"],
                "z_mm": h["z"],
                "instance": h["instance"],
                "sop_instance_uid": h["sop_uid"],
            }
            for h, dest in jobs
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s; manifest: {out / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
