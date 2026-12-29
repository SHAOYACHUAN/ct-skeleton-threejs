"""Build a 3D skeleton mesh from the hybrid bone mask (AI + threshold).

This replaces the old threshold-only mesh for cases where the threshold mesh
contains gaps and detached high-density calcifications.  The mesh grid matches
the web volume grid; a light morphological closing fills small breaks, then the
binary field is Gaussian-smoothed, Marching-Cubed and Taubin-smoothed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage
from skimage import measure

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask", default="data/dl/hybrid_mask_320.npy")
    ap.add_argument("--meta", default="web/data/meta.json")
    ap.add_argument("--out", default="web/data/skeleton_hybrid.glb")
    ap.add_argument("--closing", type=int, default=1, help="3D binary closing iterations (0 = off)")
    ap.add_argument("--fill", action="store_true", help="fill enclosed 3D holes before smoothing")
    ap.add_argument("--sigma", type=float, default=0.9)
    ap.add_argument("--taubin", type=int, default=5)
    ap.add_argument("--update-meta", action="store_true",
                    help="write mesh statistics/method back into the meta.json passed by --meta")
    args = ap.parse_args()

    meta = json.loads((ROOT / args.meta).read_text(encoding="utf-8"))
    W, H, D = meta["volume"]["extent_mm"]
    nx, ny, nz = meta["volume"]["dims"]
    mask = np.load(ROOT / args.mask).astype(bool)
    assert mask.shape == (nz, ny, nx), (mask.shape, (nz, ny, nx))
    print("mask", mask.shape, "voxels", int(mask.sum()))

    if args.closing:
        st = np.ones((3, 3, 3), dtype=bool)
        before = int(mask.sum())
        mask = ndimage.binary_closing(mask, structure=st, iterations=args.closing)
        print(f"closing x{args.closing}: {before} -> {int(mask.sum())} voxels")
    if args.fill:
        before = int(mask.sum())
        mask = ndimage.binary_fill_holes(mask)
        print(f"fill holes: {before} -> {int(mask.sum())} voxels")

    field = ndimage.gaussian_filter(mask.astype(np.float32), sigma=args.sigma)
    sx, sy, sz = W / nx, D / ny, H / nz
    verts, faces, _, _ = measure.marching_cubes(
        field, level=0.5, spacing=(sz, sy, sx), allow_degenerate=False
    )
    print("raw mesh", len(verts), "verts", len(faces), "faces")

    x = verts[:, 2] + 0.5 * sx - W / 2.0
    y = verts[:, 0] + 0.5 * sz - H / 2.0
    z = D / 2.0 - (verts[:, 1] + 0.5 * sy)
    V = np.stack([x, y, z], axis=1).astype(np.float32)
    mesh = trimesh.Trimesh(vertices=V, faces=faces, process=False)
    if args.taubin:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=args.taubin)
    mesh.export(ROOT / args.out)
    r = mesh.bounds
    print("saved", args.out, len(mesh.vertices), "verts", len(mesh.faces), "faces",
          "bounds", np.round(r, 1).tolist())

    if args.update_meta:
        meta_path = ROOT / args.meta
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        sk = meta.setdefault("skeleton", {})
        sk.update({
            "file": "skeleton.glb",
            "vertices": int(len(mesh.vertices)),
            "triangles": int(len(mesh.faces)),
            "threshold_hu": 120.0,
            "gaussian_sigma": float(args.sigma),
            "mesh_grid": [nx, ny, nz],
            "mesh_spacing_mm": [float(sx), float(sy), float(sz)],
            "closing_3d_iterations": int(args.closing),
            "fill_holes": bool(args.fill),
            "taubin_iterations": int(args.taubin),
            "method": "AI+threshold hybrid mask -> closing + hole fill -> Gaussian -> Marching Cubes -> Taubin",
            "bbox_mm": [float(v) for v in mesh.bounds.ravel()],
            "aabb_mm": [[float(v) for v in mesh.bounds[0]], [float(v) for v in mesh.bounds[1]]],
        })
        sk.pop("ai_cleanup", None)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("updated", meta_path)


if __name__ == "__main__":
    main()
