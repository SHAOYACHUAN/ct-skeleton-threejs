"""Process an uploaded CT (DICOM zip or NIfTI) into a web-viewable skeleton case.

Run from the CPU/GPU environment with TotalSegmentator installed (here .venv_dl).
The output directory becomes web/cases/<case-id>/ and the front end loads it
with ?case=<case-id>.  The AI model is TotalSegmentator 2.18.0 `total` fast;
hands/feet/lower legs are completed from the 120 HU threshold mask exactly like
the default CPTAC case.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import trimesh
from PIL import Image
from scipy import ndimage
from skimage import measure

ROOT = Path(__file__).resolve().parent.parent
HU_MIN, HU_MAX = -1024.0, 1800.0
BONE_LABELS = [25] + list(range(26, 51)) + [69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 91] + list(range(92, 117))
LIMB_LABELS = [69, 70, 75, 76]
VOL_DIM = 320
MAX_SLICES = 1024


def rel_to_cwd(path: Path) -> str:
    """SimpleITK's NIfTI/DICOM readers on Windows reject absolute Unicode paths.

    The workspace path contains Chinese characters.  Switching to the workspace
    and passing a relative path works around that native-library limitation.
    """
    try:
        return str(Path(path).resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    dest_resolved = dest.resolve()
    for member in zf.infolist():
        target = (dest / member.filename).resolve()
        if not str(target).startswith(str(dest_resolved)):
            raise ValueError('zip contains an unsafe path')
    zf.extractall(dest)


def dicom_series_candidates(root: Path):
    candidates = []
    dirs = [root] + [p for p in root.rglob('*') if p.is_dir()]
    seen = set()
    for folder in dirs:
        try:
            ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(folder))
        except Exception:
            ids = None
        for sid in ids or []:
            files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), sid)
            if not files:
                continue
            key = tuple(files)
            if key in seen:
                continue
            seen.add(key)
            modality = None
            description = ''
            try:
                import pydicom
                ds = pydicom.dcmread(files[0], stop_before_pixels=True, force=True)
                modality = str(getattr(ds, 'Modality', '')).upper()
                description = str(getattr(ds, 'SeriesDescription', ''))
            except Exception:
                pass
            candidates.append((modality, description, folder, sid, list(files)))
    return candidates


def read_input(path: Path, work: Path):
    suffix = path.name.lower()
    extracted = None
    if suffix.endswith('.zip'):
        extract_dir = work / 'unzipped'
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True)
        with zipfile.ZipFile(path) as zf:
            safe_extract(zf, extract_dir)
        extracted = extract_dir
    elif suffix.endswith('.nii') or suffix.endswith('.nii.gz'):
        extracted = None
    else:
        raise ValueError('只支持 .zip、.nii 或 .nii.gz')

    if extracted is not None:
        niftis = sorted(list(extracted.rglob('*.nii.gz')) + list(extracted.rglob('*.nii')), key=lambda p: p.stat().st_size, reverse=True)
        if niftis:
            input_kind = 'NIfTI'
            src = niftis[0]
            img = sitk.ReadImage(rel_to_cwd(src))
            print(f'读取 zip 内 NIfTI: {src.name}', flush=True)
        else:
            cands = dicom_series_candidates(extracted)
            if not cands:
                raise ValueError('压缩包里没有找到 DICOM 序列或 NIfTI 文件')
            ct_cands = [c for c in cands if c[0] == 'CT']
            modality, description, folder, sid, files = max(ct_cands or cands, key=lambda c: len(c[4]))
            if modality and modality != 'CT':
                raise ValueError(f'需要 CT 数据，但找到的序列 Modality={modality or "未知"}')
            print(f'读取 DICOM 序列: {len(files)} 层 | {description} | {sid}', flush=True)
            reader = sitk.ImageSeriesReader()
            reader.SetFileNames([rel_to_cwd(f) for f in files])
            img = reader.Execute()
            input_kind = 'DICOM'
    else:
        img = sitk.ReadImage(rel_to_cwd(path))
        input_kind = 'NIfTI'
        print(f'读取 NIfTI: {path.name}', flush=True)

    if img.GetDimension() != 3:
        raise ValueError('输入不是三维 CT 数据')
    img = sitk.DICOMOrient(img, 'LPS')
    return img, input_kind


def resample_slice(arr: np.ndarray, target: int, is_label: bool) -> np.ndarray:
    mode = Image.Resampling.NEAREST if is_label else Image.Resampling.BILINEAR
    if is_label:
        return np.asarray(Image.fromarray(arr.astype(np.uint8), mode='L').resize((target, target), mode), dtype=np.uint8)
    return np.asarray(Image.fromarray(arr.astype(np.float32), mode='F').resize((target, target), mode), dtype=np.float32)


def find_device(device: str) -> str:
    if device in ('cpu', 'gpu'):
        return device
    try:
        import torch
        return 'gpu' if torch.cuda.is_available() else 'cpu'
    except Exception:
        return 'cpu'


def run_segmentator(input_nii: Path, output_nii: Path, device: str) -> tuple[bool, str]:
    exe = Path(sys.executable).with_name('TotalSegmentator.exe')
    if not exe.exists():
        raise FileNotFoundError(f'TotalSegmentator CLI not found: {exe}')

    def run(dev: str) -> bool:
        cmd = [
            str(exe), '-i', str(input_nii), '-o', str(output_nii),
            '-ta', 'total', '-ml', '-f', '-d', dev, '-ns', '1',
        ]
        print('运行 TotalSegmentator:', ' '.join(cmd), flush=True)
        rc = subprocess.call(cmd)
        ok = output_nii.exists() and output_nii.stat().st_size > 1000
        print(f'TotalSegmentator {dev}: exit={rc}, output_exists={ok}', flush=True)
        return ok

    used = device
    ok = run(used)
    if not ok and device == 'gpu':
        print('GPU 推理失败，回退 CPU 重试...', flush=True)
        if output_nii.exists():
            output_nii.unlink()
        used = 'cpu'
        ok = run(used)
    if not ok:
        raise RuntimeError('TotalSegmentator 没有生成结果')
    return True, used


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--case-id', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cpu', choices=('auto', 'cpu', 'gpu'))
    ap.add_argument('--threshold', type=float, default=120.0)
    ap.add_argument('--closing', type=int, default=2)
    ap.add_argument('--sigma', type=float, default=0.9)
    ap.add_argument('--keep-temp', action='store_true')
    args = ap.parse_args()

    t0 = time.time()
    os.chdir(ROOT)
    input_path = Path(args.input)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path('data') / 'uploads' / args.case_id / 'work'
    work.mkdir(parents=True, exist_ok=True)

    img, input_kind = read_input(input_path, work)
    nx, ny, nz = img.GetSize()
    sx, sy, sz = img.GetSpacing()
    W, D, H = nx * sx, ny * sy, nz * sz
    nz_target = min(nz, MAX_SLICES)
    print(f'native: {nx}x{ny}x{nz}, spacing {sx:.5f}x{sy:.5f}x{sz:.4f} mm, FOV {W:.1f}x{D:.1f}x{H:.1f} mm', flush=True)
    print(f'target volume: {VOL_DIM}x{VOL_DIM}x{nz_target}', flush=True)

    # Keep the full-resolution oriented CT for AI inference.
    ai_input = work / 'ct_lps.nii.gz'
    sitk.WriteImage(img, rel_to_cwd(ai_input), True)
    seg_path = work / 'seg_total.nii.gz'
    requested = find_device(args.device)
    print(f'requested device: {args.device} -> {requested}', flush=True)
    _, used_device = run_segmentator(ai_input, seg_path, requested)
    print(f'AI finished on {used_device}, elapsed {time.time() - t0:.0f}s', flush=True)

    # Make sure the label image has the same geometry as the CT.  TotalSegmentator
    # normally preserves the input grid; this is a safety net for odd cases.
    seg_img = sitk.ReadImage(rel_to_cwd(seg_path))
    if seg_img.GetSize() != img.GetSize():
        print('label grid differs from input; resampling labels to input grid', flush=True)
        seg_img = sitk.Resample(seg_img, img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, seg_img.GetPixelID())
    ct_arr = sitk.GetArrayFromImage(img).astype(np.float32)
    lab_arr = sitk.GetArrayFromImage(seg_img).astype(np.uint8)
    if ct_arr.shape != lab_arr.shape:
        raise RuntimeError(f'CT/label shape mismatch: {ct_arr.shape} vs {lab_arr.shape}')

    z_idx = np.linspace(0, nz - 1, nz_target).round().astype(int)
    target_ct = np.empty((nz_target, VOL_DIM, VOL_DIM), dtype=np.float32)
    target_lab = np.empty((nz_target, VOL_DIM, VOL_DIM), dtype=np.uint8)
    for i, zi in enumerate(z_idx):
        target_ct[i] = resample_slice(ct_arr[zi], VOL_DIM, False)
        target_lab[i] = resample_slice(lab_arr[zi], VOL_DIM, True)
    del ct_arr, lab_arr
    sx_t, sy_t, sz_t = W / VOL_DIM, D / VOL_DIM, H / nz_target

    # Body-only display volume: keep the largest soft-tissue component, drop the
    # CT table/cradle.  If the image is a local crop where this would discard real
    # anatomy, leave it untouched.
    low = target_ct > -500.0
    body_lab, body_n = ndimage.label(low, structure=np.ones((3, 3, 3), dtype=bool))
    if body_n > 0:
        body_sizes = np.bincount(body_lab.ravel())
        body_id = int(np.argmax(body_sizes[1:]) + 1)
        if body_sizes[body_id] >= 0.3 * low.sum():
            remove = low & (body_lab != body_id)
            target_ct[remove] = HU_MIN
            print(f'removed {int(remove.sum())} non-body voxels', flush=True)
    del low, body_lab

    vol8 = np.clip((target_ct - HU_MIN) / (HU_MAX - HU_MIN) * 255.0 + 0.5, 0, 255).astype(np.uint8)

    # Threshold bone evidence at the target grid.
    thresh = target_ct > args.threshold
    high = target_ct > 600.0
    comp_labels, n_comp = ndimage.label(thresh, structure=np.ones((3, 3, 3), dtype=bool))
    comp_sizes = np.bincount(comp_labels.ravel())
    high_counts = np.bincount(comp_labels[high], minlength=n_comp + 1)
    keep_comp = (high_counts >= 1) & (comp_sizes >= 200)
    keep_comp[0] = False
    threshold_mask = keep_comp[comp_labels]
    print(f'threshold: {n_comp} comps, {int(keep_comp.sum())} kept, {int(threshold_mask.sum())} voxels', flush=True)

    ai_all = np.isin(target_lab, BONE_LABELS)
    n_ai = int(ai_all.sum())
    print(f'AI bone voxels: {n_ai}', flush=True)
    limb = np.isin(target_lab, LIMB_LABELS)
    if n_ai == 0:
        print('warning: no AI bone labels returned; falling back to threshold mask', flush=True)
        hybrid = threshold_mask
        keep_ids = []
    else:
        dist_mm = ndimage.distance_transform_edt(~limb, sampling=(sz_t, sy_t, sx_t))
        keep_ids = []
        for cid in range(1, n_comp + 1):
            if not keep_comp[cid]:
                continue
            m = comp_labels == cid
            overlap = int((m & ai_all).sum())
            min_dist = float(dist_mm[m].min())
            if overlap >= 20 or min_dist <= 35.0:
                keep_ids.append(cid)
        hybrid = ai_all.copy()
        for cid in keep_ids:
            hybrid |= comp_labels == cid
        print(f'hybrid: AI + {len(keep_ids)} threshold comps -> {int(hybrid.sum())} voxels', flush=True)
        del dist_mm

    if args.closing:
        hybrid = ndimage.binary_closing(hybrid, structure=np.ones((3, 3, 3), dtype=bool), iterations=args.closing)
    hybrid = ndimage.binary_fill_holes(hybrid)
    print(f'after closing+fill: {int(hybrid.sum())} voxels', flush=True)

    (out / 'volume.bin').write_bytes(vol8.tobytes())
    (out / 'bone_mask.bin').write_bytes(hybrid.astype(np.uint8).tobytes())

    # Mesh from the same final mask so the skeleton and volume agrees.
    field = ndimage.gaussian_filter(hybrid.astype(np.float32), sigma=args.sigma)
    verts, faces, _, _ = measure.marching_cubes(field, level=0.5, spacing=(sz_t, sy_t, sx_t), allow_degenerate=False)
    x = verts[:, 2] + 0.5 * sx_t - W / 2.0
    y = verts[:, 0] + 0.5 * sz_t - H / 2.0
    z = D / 2.0 - (verts[:, 1] + 0.5 * sy_t)
    V = np.stack([x, y, z], axis=1).astype(np.float32)
    mesh = trimesh.Trimesh(vertices=V, faces=faces, process=False)
    trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=5)
    mesh.export(out / 'skeleton.glb')
    print(f'mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces', flush=True)

    meta = {
        'title': 'Uploaded CT — skeleton reconstruction',
        'case_id': args.case_id,
        'source': {'project': 'User upload', 'kind': input_kind, 'filename': input_path.name},
        'patient': {},
        'native': {
            'slices_total': int(nz), 'slices_downloaded': int(nz),
            'pixel_spacing_mm': float(sx), 'slice_spacing_mm': float(sz),
            'rows': int(ny), 'cols': int(nx),
        },
        'volume': {
            'file': 'volume.bin', 'dims': [VOL_DIM, VOL_DIM, int(nz_target)],
            'extent_mm': [float(W), float(H), float(D)],
            'spacing_mm': [float(sx_t), float(sy_t), float(sz_t)],
            'window_hu': [HU_MIN, HU_MAX], 'bytes': int(vol8.nbytes),
            'table_removed': True,
        },
        'frame': {'z_min_mm': 0.0, 'z_max_mm': float(H), 'dz_mm': float(sz_t)},
        'display': {
            'kicker': 'UPLOADED CT · AI SKELETON',
            'source': '本机上传 CT · 自动重建',
            'native': f'{nz} 层 · {nx}×{ny} · 像素 {sx:.4f} mm',
            'stack': f'{nz_target} 层 · 层距 {sz_t:.2f} mm',
            'note': '由本机上传数据生成 · TotalSegmentator total-fast 骨掩膜 + 阈值补全 · 仅供三维可视化与教学演示，不用于医疗诊断。',
        },
        'skeleton': {
            'file': 'skeleton.glb', 'vertices': int(len(mesh.vertices)), 'triangles': int(len(mesh.faces)),
            'threshold_hu': float(args.threshold), 'gaussian_sigma': float(args.sigma),
            'mesh_grid': [VOL_DIM, VOL_DIM, int(nz_target)], 'mesh_spacing_mm': [float(sx_t), float(sy_t), float(sz_t)],
            'closing_3d_iterations': int(args.closing), 'fill_holes': True, 'taubin_iterations': 5,
            'bbox_mm': [float(v) for v in mesh.bounds.ravel()],
            'aabb_mm': [[float(v) for v in mesh.bounds[0]], [float(v) for v in mesh.bounds[1]]],
            'method': 'AI+threshold hybrid mask -> closing + hole fill -> Gaussian -> Marching Cubes -> Taubin',
        },
        'bone_mask': {
            'file': 'bone_mask.bin', 'dims': [VOL_DIM, VOL_DIM, int(nz_target)], 'bytes': int(hybrid.size),
            'ai_model': 'TotalSegmentator 2.18.0 total fast (3 mm)',
            'device': used_device,
            'method': 'AI bone labels + threshold 120 HU supported components; 2-voxel closing + hole fill',
            'kept_threshold_components': [int(x) for x in keep_ids],
        },
        'generated': {'when': time.strftime('%Y-%m-%dT%H:%M:%S'), 'script': 'scripts/process_upload_case.py', 'seconds': round(time.time() - t0, 1)},
    }
    (out / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'done {args.case_id} in {time.time() - t0:.0f}s', flush=True)

    if not args.keep_temp:
        for p in (ai_input, seg_path):
            try:
                p.unlink()
            except OSError:
                pass


if __name__ == '__main__':
    main()
