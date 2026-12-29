"""Build web assets (volume texture + skeleton mesh) from a whole-body CT.

Default input: CPTAC-SAR patient C3N-00875 (see scripts/fetch_cptac_ct.py).
The geometry (rows, columns, pixel spacing, slice spacing) is read from the
manifest, so the same script can be used for other DICOM series with the same
manifest layout.

Pipeline
--------
1. read the downloaded DICOM slices in z order, converting to HU
2. resample to (a) an 8-bit volume for the Three.js 3D texture and
   (b) a higher-resolution grid for bone segmentation
3. threshold bone (HU), fill enclosed holes, label connected components and
   keep the skeleton (+ large elongated detached limbs)
4. Gaussian smoothing -> Marching Cubes -> Taubin smoothing -> GLB
5. write web/data/{volume.bin,skeleton.glb,meta.json} + debug previews
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import fast_simplification
import numpy as np
import pydicom
import trimesh
from PIL import Image
from scipy import ndimage
from skimage import measure

HU_MIN = -1024.0
HU_MAX = 1800.0


def read_hu(ds) -> np.ndarray:
    arr = ds.pixel_array.astype(np.float32)
    return arr * float(getattr(ds, "RescaleSlope", 1.0)) + float(getattr(ds, "RescaleIntercept", 0.0))


def resize_hu(hu: np.ndarray, cols: int, rows: int) -> np.ndarray:
    """Bilinear resample of a float32 HU slice to the target grid."""
    return np.asarray(
        Image.fromarray(hu, mode="F").resize((cols, rows), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dicom", default="data/cptac_ct")
    ap.add_argument("--out", default="web/data")
    ap.add_argument("--threshold", type=float, default=120.0,
                    help="bone threshold in HU (low-dose PET/CT ribs need ~120 HU)")
    ap.add_argument("--min-voxels", type=int, default=200, help="minimum connected component size")
    ap.add_argument("--bone-hu", type=float, default=600.0,
                    help="strong-bone HU used to tell real bone from the CT table/cradle "
                         "(the cradle here peaks at 549 HU)")
    ap.add_argument("--min-high-voxels", type=int, default=1,
                    help="keep a non-main component if it contains at least this many voxels above --bone-hu")
    ap.add_argument("--no-clean-volume", action="store_true",
                    help="keep the raw CT (including the CT table/cradle) in volume.bin")
    ap.add_argument("--sigma", type=float, default=0.8, help="gaussian smoothing (voxels) before Marching Cubes")
    ap.add_argument("--open", dest="open_iters", type=int, default=0,
                    help="binary opening iterations (3D, 6-neighbourhood) to strip thin sheets/spikes")
    ap.add_argument("--open2d", dest="open2d_iters", type=int, default=0,
                    help="per-slice 2D binary opening iterations (3x3, keeps small bones better)")
    ap.add_argument("--target-triangles", type=int, default=0,
                    help="simplify to this triangle count; 0 = keep the full Marching Cubes mesh "
                         "(recommended: quadric simplification creates long sliver edges on thin bone)")
    ap.add_argument("--mesh-scale", type=int, default=1, choices=(1, 2),
                    help="block-average the mesh field by this factor before Marching Cubes")
    ap.add_argument("--mesh-cols", type=int, default=384, help="mesh grid columns (in-plane resolution)")
    ap.add_argument("--mesh-rows", type=int, default=384, help="mesh grid rows (in-plane resolution)")
    ap.add_argument("--vol-cols", type=int, default=320, help="web volume columns")
    ap.add_argument("--vol-rows", type=int, default=320, help="web volume rows")
    ap.add_argument("--no-fill", action="store_true", help="do not 3D-fill enclosed marrow cavities")
    ap.add_argument("--skip-mesh", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    dicom_dir = Path(args.dicom)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((dicom_dir / "manifest.json").read_text(encoding="utf-8"))
    frames = sorted(manifest["frames"], key=lambda f: f["z_mm"])
    nz = len(frames)
    zs = np.array([f["z_mm"] for f in frames])
    dz = float(np.median(np.diff(zs)))
    z_span = float(zs[-1] - zs[0])
    grid = manifest["grid"]
    native_rows = int(grid["rows"])
    native_cols = int(grid["cols"])
    px = [float(v) for v in grid["pixel_spacing_mm"]]
    sy_native, sx_native = px[0], px[1]  # DICOM PixelSpacing = [row, column]
    W = native_cols * sx_native
    D = native_rows * sy_native
    H = nz * dz
    print(
        f"{nz} slices, z {zs[0]:.2f}..{zs[-1]:.2f} mm, dz={dz:.4f} mm, span={z_span:.2f} mm\n"
        f"native {native_rows}x{native_cols}, pixel {sy_native:.6f}x{sx_native:.6f} mm, "
        f"slice thickness {grid.get('slice_thickness_mm')} mm\n"
        f"physical extents: W={W:.2f} H={H:.2f} D={D:.2f} mm"
    )

    nx_vol, ny_vol = args.vol_cols, args.vol_rows
    mesh_rows, mesh_cols = args.mesh_rows, args.mesh_cols
    mesh_hu = np.empty((nz, mesh_rows, mesh_cols), dtype=np.float32)
    vol8 = np.empty((nz, ny_vol, nx_vol), dtype=np.uint8)
    mip_cor = np.zeros((nz, mesh_rows), dtype=bool)
    mip_sag = np.zeros((nz, mesh_cols), dtype=bool)

    print("reading DICOM slices ...")
    for i, f in enumerate(frames):
        ds = pydicom.dcmread(dicom_dir / f["file"])
        hu = read_hu(ds)
        assert hu.shape == (native_rows, native_cols), (f["file"], hu.shape)
        mh = resize_hu(hu, mesh_cols, mesh_rows)
        mesh_hu[i] = mh
        small = resize_hu(hu, nx_vol, ny_vol)
        vol8[i] = np.clip((small - HU_MIN) / (HU_MAX - HU_MIN) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        m = mh > args.threshold
        mip_cor[i] = m.any(axis=1)
        mip_sag[i] = m.any(axis=0)
        if (i + 1) % 100 == 0 or i + 1 == nz:
            print(f"  {i + 1}/{nz}")

    insp = Path("data/inspect"); insp.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mip_cor.T[::-1] * 255).astype(np.uint8)).save(insp / "mip_sagittal.png")
    Image.fromarray((mip_sag.T[::-1] * 255).astype(np.uint8)).save(insp / "mip_coronal.png")
    for frac in (0.25, 0.45, 0.65, 0.85):
        idx = int(frac * (nz - 1))
        Image.fromarray((mesh_hu[idx] > args.threshold).astype(np.uint8) * 255).save(
            insp / f"mask_axial_{idx}.png"
        )

    source_info = dict(manifest["source"])

    meta = {
        "title": "CPTAC-SAR whole-body CT (C3N-00875) — skeleton reconstruction",
        "source": source_info,
        "patient": manifest["patient"],
        "native": {
            "slices_total": int(manifest.get("grid", {}).get("slices_total", nz)),
            "slices_downloaded": nz,
            "slice_step": int(grid.get("slice_step", 1)),
            "pixel_spacing_mm": sx_native,
            "slice_spacing_mm": dz,
            "slice_thickness_mm": grid.get("slice_thickness_mm"),
            "rows": native_rows,
            "cols": native_cols,
        },
        "volume": {
            "file": "volume.bin",
            "dims": [nx_vol, ny_vol, nz],
            "extent_mm": [W, H, D],
            "spacing_mm": [W / nx_vol, D / ny_vol, dz],
            "window_hu": [HU_MIN, HU_MAX],
            "bytes": int(vol8.nbytes),
            "table_removed": not args.no_clean_volume,
        },
        "frame": {
            "z_min_mm": float(zs[0]),
            "z_max_mm": float(zs[-1]),
            "dz_mm": dz,
        },
        "display": {
            "kicker": "CPTAC-SAR · WHOLE-BODY CT",
            "source": "TCIA CPTAC-SAR · 60Y 男性",
            "native": f"{nz} 层 · {native_cols}×{native_rows} · 像素 {sx_native:.4f} mm",
            "stack": f"{nz} 层 · 层距 {dz:g} mm",
            "note": "数据来自 NCI Imaging Data Commons / CPTAC-SAR（CC BY 4.0）· 仅供三维可视化与教学演示，不用于医疗诊断。",
        },
    }

    if not args.skip_mesh:
        print("bone segmentation ...")
        mask = mesh_hu > args.threshold
        if not args.no_fill:
            filled = ndimage.binary_fill_holes(mask)
            print(f"  filled {int(filled.sum() - mask.sum())} enclosed voxels (marrow cavities)")
            mask = filled
        lab, n_comp = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
        sizes = np.bincount(lab.ravel())
        objects = ndimage.find_objects(lab)

        # The CT table / patient cradle can be large and elongated too, but it has
        # no strong-bone voxels. Keep the main skeleton plus every other component
        # that has enough voxels above --bone-hu (ribs, sternum, hands, feet, etc.).
        high_counts = np.bincount(lab[mesh_hu > args.bone_hu].ravel(), minlength=n_comp + 1)
        main_id = int(np.argmax(high_counts[1:]) + 1)
        keep_ids = [main_id]
        for cid in range(1, n_comp + 1):
            if cid == main_id or sizes[cid] < args.min_voxels:
                continue
            if high_counts[cid] >= args.min_high_voxels:
                keep_ids.append(cid)

        order = np.argsort(high_counts)[::-1][:16]
        for cid in order:
            if cid == 0:
                continue
            zz, yy, xx = objects[cid - 1]
            mh = float(ndimage.maximum(mesh_hu, lab, index=int(cid)))
            decision = "KEEP" if cid in keep_ids else "drop"
            print(f"    comp {cid}: {int(sizes[cid]):>10,} vox | max HU {mh:6.0f} | "
                  f"high> {args.bone_hu:g}: {int(high_counts[cid]):>9,} | "
                  f"z {zz.start}-{zz.stop} y {yy.start}-{yy.stop} x {xx.start}-{xx.stop} | {decision}")

        keep = np.isin(lab, keep_ids)
        print(f"  components: {n_comp}, kept {len(keep_ids)}, bone voxels {int(keep.sum())}, "
              f"dropped {int(mask.sum() - keep.sum())}")

        if args.open_iters:
            st = ndimage.generate_binary_structure(3, 1)
            before = int(keep.sum())
            keep = ndimage.binary_opening(keep, structure=st, iterations=args.open_iters)
            print(f"  opening3d x{args.open_iters}: {before} -> {int(keep.sum())} voxels")
        if args.open2d_iters:
            st2 = ndimage.generate_binary_structure(2, 1)[None]
            before = int(keep.sum())
            keep = ndimage.binary_opening(keep, structure=st2, iterations=args.open2d_iters)
            print(f"  opening2d x{args.open2d_iters}: {before} -> {int(keep.sum())} voxels")
        mesh_hu[~keep] = -1024.0
        del lab, mask, keep

        print(f"gaussian smoothing sigma={args.sigma} ...")
        mesh_hu = ndimage.gaussian_filter(mesh_hu, sigma=(args.sigma, args.sigma, args.sigma))

        f = args.mesh_scale
        if f > 1:
            nzs = mesh_hu.shape[0] // f
            nrs = mesh_hu.shape[1] // f
            ncs = mesh_hu.shape[2] // f
            mesh_hu = (
                mesh_hu[: nzs * f, : nrs * f, : ncs * f]
                .reshape(nzs, f, nrs, f, ncs, f)
                .mean(axis=(1, 3, 5))
            )
            print(f"  mesh field downsampled x{f} -> {mesh_hu.shape}")
        sx_m = (W / mesh_cols) * f
        sy_m = (D / mesh_rows) * f
        sz_m = dz * f

        print("Marching Cubes ...")
        verts, faces, _, _ = measure.marching_cubes(
            mesh_hu, level=args.threshold, spacing=(sz_m, sy_m, sx_m), allow_degenerate=False
        )
        print(f"  raw: {len(verts):,} vertices, {len(faces):,} triangles")

        x = verts[:, 2] + 0.5 * sx_m - W / 2.0
        y = verts[:, 0] + 0.5 * sz_m - H / 2.0
        z = D / 2.0 - (verts[:, 1] + 0.5 * sy_m)
        V = np.stack([x, y, z], axis=1).astype(np.float32)
        del mesh_hu, verts

        if args.target_triangles and len(faces) > args.target_triangles:
            target_reduction = 1.0 - args.target_triangles / len(faces)
            print(f"simplifying: target {args.target_triangles:,} triangles (reduce {target_reduction:.2%}) ...")
            V, faces = fast_simplification.simplify(
                V, faces.astype(np.int32), target_reduction=float(target_reduction), agg=7
            )
            V = np.asarray(V, dtype=np.float32)
            faces = np.asarray(faces, dtype=np.int32)
            print(f"  simplified: {len(V):,} vertices, {len(faces):,} triangles")

        mesh = trimesh.Trimesh(vertices=V, faces=faces, process=False)
        print("Taubin smoothing (5 iterations) ...")
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=5)
        mesh.export(out / "skeleton.glb")
        print(f"skeleton.glb: {(out / 'skeleton.glb').stat().st_size / 1048576:.1f} MB")

        meta["skeleton"] = {
            "file": "skeleton.glb",
            "vertices": int(len(mesh.vertices)),
            "triangles": int(len(mesh.faces)),
            "threshold_hu": args.threshold,
            "min_component_voxels": args.min_voxels,
            "gaussian_sigma": args.sigma,
            "mesh_grid": [mesh_cols, mesh_rows, nz],
            "mesh_spacing_mm": [sx_m, sy_m, sz_m],
            "mesh_scale": args.mesh_scale,
            "opening_3d_iters": args.open_iters,
            "opening_2d_iters": args.open2d_iters,
            "kept_components": len(keep_ids),
            "component_policy": (
                "skeleton chosen by the most strong-bone voxels (> bone_hu); every other component is kept "
                "if it has at least min_high_voxels voxels above bone_hu; this keeps ribs and small bones "
                "while excluding the CT table/cradle (which has no voxels above bone_hu)"
            ),
            "simplification": args.target_triangles or "none",
            "bbox_mm": [float(v) for v in mesh.bounds.ravel()],
            "aabb_mm": [
                [float(v) for v in mesh.bounds[0]],
                [float(v) for v in mesh.bounds[1]],
            ],
            "method": "HU threshold + connected components + 3D hole fill + Gaussian smoothing "
                      "+ Marching Cubes + Taubin smoothing (no mesh simplification)",
        }

    if not args.no_clean_volume:
        # The CT table/cradle is a separate soft-tissue component below the patient.
        # Keep the body's largest component at -500 HU and zero everything else, so
        # the 2D slices, slice stack and volume rendering show only the patient.
        print("cleaning volume: keeping the largest soft-tissue connected component ...")
        low_raw = int(np.clip(((-500.0 - HU_MIN) / (HU_MAX - HU_MIN)) * 255.0 + 0.5, 0, 255))
        low_mask = vol8 > low_raw
        lab_v, n_v = ndimage.label(low_mask, structure=np.ones((3, 3, 3), dtype=bool))
        sizes_v = np.bincount(lab_v.ravel())
        body_id = int(np.argmax(sizes_v[1:]) + 1)
        remove = low_mask & (lab_v != body_id)
        removed = int(remove.sum())
        vol8[remove] = 0
        print(f"  removed {removed:,} voxels from {n_v - 1} non-body components (table/cradle, noise)")
        del lab_v, low_mask, remove

    meta["generated"] = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "script": "scripts/build_assets.py"}
    (out / "volume.bin").write_bytes(vol8.tobytes())
    print(f"volume.bin: {vol8.nbytes / 1048576:.1f} MB ({nx_vol}x{ny_vol}x{nz})")
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"meta.json written. total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
