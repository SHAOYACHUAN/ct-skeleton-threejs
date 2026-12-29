"""Remove small detached calcification-like mesh components unsupported by the AI bone mask.

The high-resolution Marching Cubes mesh is kept as-is; only whole connected
components with no vertex inside the (1-voxel dilated) hybrid bone mask are
removed.  This drops isolated costal/aortic calcification-like pieces while
keeping the bone surface detail and the feet/hand fragments.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
MESH = ROOT / "web/data/skeleton.glb"
MASK = ROOT / "data/dl/hybrid_mask_320.npy"
META = ROOT / "web/data/meta.json"
BACKUP = ROOT / "data/dl/skeleton_before_ai_cleanup.glb"


def main() -> None:
    m = trimesh.load(MESH, force="mesh", process=False)
    print("original", len(m.vertices), "vertices", len(m.faces), "faces")

    mask = ndimage.binary_dilation(np.load(MASK), iterations=1)
    V = m.vertices
    u = (V[:, 0] + 250.0) / 500.0
    v = (-V[:, 2] + 250.0) / 500.0
    w = (V[:, 1] + 975.0) / 1950.0
    ix = np.clip((u * 320).astype(int), 0, 319)
    iy = np.clip((v * 320).astype(int), 0, 319)
    iz = np.clip((w * 975).astype(int), 0, 974)
    support = mask[iz, iy, ix]
    print(f"vertex support {float(support.mean()):.4f}")

    # Vertex-connected components; some are separate calcification pieces.
    comps = trimesh.graph.connected_components(m.edges_unique, nodes=np.arange(len(V)))
    removed = []
    remove_vertex = np.zeros(len(V), dtype=bool)
    for c in comps:
        if not support[c].any():
            remove_vertex[c] = True
            removed.append((len(c), V[c].mean(axis=0), V[c].min(axis=0), V[c].max(axis=0)))
    print(f"removing {len(removed)} components, {int(remove_vertex.sum())} vertices")

    # Remove faces touching a removed component.
    keep_faces = ~remove_vertex[m.faces].any(axis=1)
    print(f"removed {int((~keep_faces).sum())} faces")
    if ~keep_faces.any():
        pass
    if not BACKUP.exists():
        shutil.copy2(MESH, BACKUP)
        print("backup", BACKUP)

    clean = trimesh.Trimesh(vertices=V, faces=m.faces[keep_faces], process=False)
    clean.remove_unreferenced_vertices()
    clean.export(MESH)
    print("cleaned", len(clean.vertices), "vertices", len(clean.faces), "faces")

    meta = json.loads(META.read_text(encoding="utf-8"))
    sk = meta.setdefault("skeleton", {})
    sk["vertices"] = int(len(clean.vertices))
    sk["triangles"] = int(len(clean.faces))
    sk["ai_cleanup"] = {
        "method": "removed mesh components with no vertices in the 1-voxel-dilated hybrid AI bone mask",
        "removed_components": len(removed),
        "removed_vertices": int(remove_vertex.sum()),
        "removed_faces": int((~keep_faces).sum()),
    }
    META.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("updated meta.json")


if __name__ == "__main__":
    main()
