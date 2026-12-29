"""Build web assets (volume texture + skeleton mesh) from the downloaded VHP CT.

Pipeline
--------
1. read the downloaded DICOM slices in z order
2. resample to (a) an 8-bit volume for the Three.js 3D texture and
   (b) a 1.875 mm in-plane / 2 mm slice grid for bone segmentation
3. threshold bone (HU), drop tiny connected components, smooth
4. Marching Cubes -> bone surface mesh -> simplify -> GLB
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

# native geometry of the downloaded series
NATIVE_COLS = 522
NATIVE_ROWS = 552
MESH_SX = MESH_SY = 1.875  # mm, after 2x in-plane downsampling

HU_MIN = -1024.0
HU_MAX = 1800.0


def read_hu(ds) -> np.ndarray:
    arr = ds.pixel_array.astype(np.float32)
    return arr * float(getattr(ds, "RescaleSlope", 1.0)) + float(getattr(ds, "RescaleIntercept", 0.0))


def save_window_png(hu: np.ndarray, path: Path, low: float = -500.0, high: float = 1500.0) -> None:
    g = np.clip((hu - low) / (high - low) * 255.0, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(g).save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dicom", default="data/dicom")
    ap.add_argument("--out", default="web/data")
    ap.add_argument("--threshold", type=float, default=220.0, help="bone threshold in HU")
    ap.add_argument("--min-voxels", type=int, default=400, help="minimum connected component size")
    ap.add_argument("--limb-min-voxels", type=int, default=10_000,
                    help="extra (non-main) components kept only if at least this large ...")
    ap.add_argument("--limb-min-span", type=int, default=120,
                    help="... and spanning at least this many slices (drops dense support slabs)")
    ap.add_argument("--slab-min-voxels", type=int, default=30_000,
                    help="dropped high-density components this large are treated as positioning blocks "
                         "and their bounding boxes are erased from the 8-bit volume too")
    ap.add_argument("--no-clean-volume", action="store_true",
                    help="keep the raw CT (including positioning blocks) in volume.bin")
    ap.add_argument("--sigma", type=float, default=0.8, help="gaussian smoothing (voxels) before Marching Cubes")
    ap.add_argument("--open", dest="open_iters", type=int, default=0,
                    help="binary opening iterations (3D, 6-neighbourhood) to strip thin sheets/spikes")
    ap.add_argument("--open2d", dest="open2d_iters", type=int, default=0,
                    help="per-slice 2D binary opening iterations (3x3, keeps small bones better)")
    ap.add_argument("--target-triangles", type=int, default=0,
                    help="simplify to this triangle count; 0 = keep the full Marching Cubes mesh "
                         "(recommended: quadric simplification creates long sliver edges on thin bone)")
    ap.add_argument("--mesh-scale", type=int, default=1, choices=(1, 2),
                    help="block-average the mesh field by this factor before Marching Cubes "
                         "(2 gives ~quarter the triangles and a cleaner, softer surface)")
    ap.add_argument("--vol-cols", type=int, default=256)
    ap.add_argument("--vol-rows", type=int, default=242)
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
    print(f"{nz} slices, z {zs[0]:.2f}..{zs[-1]:.2f} mm, dz={dz:.4f} mm, span={z_span:.2f} mm")

    nx_vol, ny_vol = args.vol_cols, args.vol_rows
    W = NATIVE_COLS * 0.9375
    D = NATIVE_ROWS * 0.9375
    H = nz * dz
    mesh_rows = NATIVE_ROWS // 2  # 276
    mesh_cols = NATIVE_COLS // 2  # 261
    print(f"physical extents: W={W:.2f} H={H:.2f} D={D:.2f} mm (mesh grid {mesh_cols}x{mesh_rows})")

    mesh_hu = np.empty((nz, mesh_rows, mesh_cols), dtype=np.float32)
    vol8 = np.empty((nz, ny_vol, nx_vol), dtype=np.uint8)
    # max-intensity projections of the raw bone mask (for debug previews)
    mip_cor = np.zeros((nz, mesh_rows), dtype=bool)  # view from anterior: z vs row -> sagittal
    mip_sag = np.zeros((nz, mesh_cols), dtype=bool)  # view from side: z vs col -> coronal

    print("reading DICOM slices ...")
    for i, f in enumerate(frames):
        ds = pydicom.dcmread(dicom_dir / f["file"])
        hu = read_hu(ds)
        assert hu.shape == (NATIVE_ROWS, NATIVE_COLS), (f["file"], hu.shape)
        half = hu.reshape(mesh_rows, 2, mesh_cols, 2).mean(axis=(1, 3))
        mesh_hu[i] = half
        small = np.asarray(
            Image.fromarray(half).resize((nx_vol, ny_vol), Image.Resampling.BILINEAR), dtype=np.float32
        )
        vol8[i] = np.clip((small - HU_MIN) / (HU_MAX - HU_MIN) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        m = half > args.threshold
        mip_cor[i] = m.any(axis=1)
        mip_sag[i] = m.any(axis=0)
        if (i + 1) % 100 == 0 or i + 1 == nz:
            print(f"  {i + 1}/{nz}")

    insp = Path("data/inspect")
    insp.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mip_cor.T[::-1] * 255).astype(np.uint8)).save(insp / "mip_sagittal.png")
    Image.fromarray((mip_sag.T[::-1] * 255).astype(np.uint8)).save(insp / "mip_coronal.png")
    for frac in (0.25, 0.45, 0.65, 0.85):
        idx = int(frac * (nz - 1))
        Image.fromarray((mesh_hu[idx] > args.threshold).astype(np.uint8) * 255).save(insp / f"mask_axial_{idx}.png")

    source_info = dict(manifest["source"])
    source_info["license"] = (
        "CC BY 4.0 (IDC series metadata; DOI 10.5281/zenodo.24544425); "
        "original NLM Visible Human Project data are public domain"
    )
    source_info.setdefault("source_doi", "10.5281/zenodo.24544425")

    meta = {
        "title": "Visible Human Project (male) whole-body CT — skeleton reconstruction",
        "source": source_info,
        "patient": manifest["patient"],
        "native": {
            "slices_total": 1877,
            "slices_downloaded": nz,
            "slice_step": manifest["grid"]["slice_step"],
            "pixel_spacing_mm": float(manifest["grid"]["pixel_spacing_mm"][0]),
            "slice_spacing_mm": 1.0,
            "rows": NATIVE_ROWS,
            "cols": NATIVE_COLS,
        },
        "volume": {
            "file": "volume.bin",
            "dims": [nx_vol, ny_vol, nz],  # x=columns, y=rows(anterior->posterior), z=slices(inferior->superior)
            "extent_mm": [W, H, D],  # x, y(up), z(anterior) in the Three.js scene
            "spacing_mm": [W / nx_vol, D / ny_vol, dz],
            "window_hu": [HU_MIN, HU_MAX],
            "bytes": vol8.nbytes,
            "support_blocks_erased": (not args.no_clean_volume) and (not args.skip_mesh),
        },
        "frame": {
            "z_min_mm": float(zs[0]),
            "z_max_mm": float(zs[-1]),
            "dz_mm": dz,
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

        # The scan also contains positioning blocks next to the thighs and a few
        # long thin artefacts. The skeleton is the largest 3D component; the one
        # detached limb (an arm) is large and spans many slices. Dense compact
        # slabs are large but short, so keep only extra components that are both
        # big and elongated.
        main_id = int(np.argmax(sizes[1:]) + 1)
        keep_ids = [main_id]
        for cid in range(1, n_comp + 1):
            if cid == main_id or sizes[cid] < args.min_voxels:
                continue
            sl = objects[cid - 1]
            zspan = sl[0].stop - sl[0].start
            if sizes[cid] >= args.limb_min_voxels and zspan >= args.limb_min_span:
                keep_ids.append(cid)

        order = np.argsort(sizes)[::-1][:12]
        for cid in order:
            if cid == 0:
                continue
            sl = objects[cid - 1]
            zz, yy, xx = sl
            mh = float(ndimage.maximum(mesh_hu, lab, index=int(cid)))
            decision = "KEEP" if cid in keep_ids else "drop"
            print(f"    comp {cid}: {int(sizes[cid]):>9,} vox | max HU {mh:6.0f} | "
                  f"z {zz.start}-{zz.stop} y {yy.start}-{yy.stop} x {xx.start}-{xx.stop} | {decision}")

        keep = np.isin(lab, keep_ids)
        print(f"  components: {n_comp}, kept {len(keep_ids)} (main + large elongated), "
              f"bone voxels {int(keep.sum())}, dropped {int(mask.sum() - keep.sum())}")

        # Erase the positioning blocks from the 8-bit volume as well, so the slice
        # viewer, slice stack and volume rendering show only the body. Their full
        # extent is the bounding box of their dense cores (they sit in clear air
        # beside the thighs, separate from the body).
        if not args.no_clean_volume:
            slab_ids = [cid for cid in range(1, n_comp + 1)
                        if cid not in keep_ids and sizes[cid] >= args.slab_min_voxels]
            for cid in slab_ids:
                zz, yy, xx = objects[cid - 1]
                vy0 = max(0, int(round(yy.start * ny_vol / mesh_rows)))
                vy1 = min(ny_vol, int(round(yy.stop * ny_vol / mesh_rows)))
                vx0 = max(0, int(round(xx.start * nx_vol / mesh_cols)))
                vx1 = min(nx_vol, int(round(xx.stop * nx_vol / mesh_cols)))
                vol8[zz.start:zz.stop, vy0:vy1, vx0:vx1] = 0
                print(f"  erased support block bbox (comp {cid}): z {zz.start}-{zz.stop} "
                      f"rows {vy0}-{vy1} cols {vx0}-{vx1}")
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
        sx_m, sy_m, sz_m = MESH_SX * f, MESH_SY * f, dz * f

        print("Marching Cubes ...")
        verts, faces, _, _ = measure.marching_cubes(
            mesh_hu, level=args.threshold, spacing=(sz_m, sy_m, sx_m), allow_degenerate=False
        )
        print(f"  raw: {len(verts):,} vertices, {len(faces):,} triangles")

        # (slice,row,col) -> Three.js-friendly world (x right, y up, z anterior), centered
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
            "mesh_scale": args.mesh_scale,
            "opening_3d_iters": args.open_iters,
            "opening_2d_iters": args.open2d_iters,
            "kept_components": len(keep_ids),
            "component_policy": (
                "main skeleton + extra components that are large (>= limb_min_voxels) and elongated "
                "(>= limb_min_span slices); this drops the high-density positioning blocks beside the thighs"
            ),
            "simplification": args.target_triangles or "none",
            "bbox_mm": [float(v) for v in mesh.bounds.ravel()],
            "aabb_mm": [
                [float(v) for v in mesh.bounds[0]],
                [float(v) for v in mesh.bounds[1]],
            ],
            "method": "HU threshold + connected components + 3D hole fill + Gaussian smoothing "
                      "+ Marching Cubes + Taubin smoothing (no mesh simplification); "
                      "positioning blocks beside the thighs excluded",
        }

    meta["generated"] = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "script": "scripts/build_assets.py"}
    (out / "volume.bin").write_bytes(vol8.tobytes())
    print(f"volume.bin: {vol8.nbytes / 1048576:.1f} MB ({nx_vol}x{ny_vol}x{nz})")
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"meta.json written. total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
