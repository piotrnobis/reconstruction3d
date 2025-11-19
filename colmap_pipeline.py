#!/usr/bin/env python3
"""
COLMAP Reconstruction Pipeline

This module provides a high-level convenience function `run_colmap_reconstruction` to
execute a sparse + dense reconstruction using COLMAP, leveraging the already
known camera intrinsics and (optionally) the HALCON-derived extrinsics present in
`visualize_cameras_demo.py`.

Design goals:
- Minimal error handling (assumes perfect inputs, as requested).
- Idempotent-ish: can skip steps if outputs already exist (optional flags).
- Uses per-image intrinsic parameters by calling COLMAP's feature_extractor once per
  image with an `--image_list_path` to isolate that image and supply its unique
  intrinsics (OPENCV model: fx fy cx cy k1 k2 p1 p2; remaining coefficients set 0).
- Stores reference copies of generated `cameras.txt` and `images.txt` (for traceability),
  though these text files are not automatically imported by COLMAP.

Basic pipeline steps:
  1. (Optional) Write `cameras.txt` and `images.txt` for reference.
  2. Build / update feature database by extracting features per image with its own intrinsics.
  3. Run exhaustive matcher (suitable for small number of cameras). For larger sets,
     consider vocabulary_tree_matcher or spatial_matching.
  4. Run mapper to produce sparse reconstruction in `sparse/0`.
  5. Undistort images (`image_undistorter`) into `dense/` workspace.
  6. Run dense stereo (PatchMatch) + fuse into a dense point cloud.
  7. (Optional) Poisson or Delaunay meshing can be appended.

Usage example (after computing distances in visualize script):
    from colmap_pipeline import run_colmap_reconstruction
    run_colmap_reconstruction(cameras, images_dir='project/images')

Assumptions:
- COLMAP is installed and available in PATH as `colmap`.
- `cameras` dict is the one returned by `load_cameras(...)` in visualize_cameras_demo.py.
- Image filenames follow pattern: camera_{id}_rgb.jpeg
- Intrinsics are in meters and converted to pixel focal lengths as fx = focus / sx, fy = focus / sy.
- HALCON division model kappa is mapped to OpenCV radial k1 via k1 = -kappa.
"""
from __future__ import annotations

import os
import subprocess
import copy
import tempfile
from pathlib import Path
from typing import Dict, Optional, Any

from colmap_utils import write_colmap_cameras, write_colmap_images
import sqlite3
import cv2
import numpy as np


# Type hint imports only (avoid circular imports at runtime)
try:
    from visualize_cameras_demo import Camera  # noqa: F401
except Exception:
    Camera = object  # fallback for static type checking


def _run(cmd: list[str], cwd: Optional[str] = None, env: Optional[dict] = None) -> None:
    """Run a shell command with headless Qt fallback.

    We enforce QT_QPA_PLATFORM=offscreen to avoid xcb display errors on headless systems.
    If that fails with a SIGABRT, we retry once with 'minimal'.
    """
    merged_env = copy.deepcopy(os.environ)
    if env:
        merged_env.update(env)
    # Set default platform if not provided
    merged_env.setdefault("QT_QPA_PLATFORM", "offscreen")
    print("[CMD]", " ".join(cmd), f"(QT_QPA_PLATFORM={merged_env['QT_QPA_PLATFORM']})")
    try:
        subprocess.run(cmd, check=True, cwd=cwd, env=merged_env)
    except subprocess.CalledProcessError as e:
        # Retry logic if offscreen fails; look for common Qt abort scenario
        if merged_env.get("QT_QPA_PLATFORM") == "offscreen":
            print("[WARN] offscreen platform failed, retrying with QT_QPA_PLATFORM=minimal ...")
            merged_env["QT_QPA_PLATFORM"] = "minimal"
            subprocess.run(cmd, check=True, cwd=cwd, env=merged_env)
        else:
            raise e


def run_colmap_reconstruction(
    cameras: Dict[int, Any],
    camera_poses: Optional[Dict[int, Any]] = None,
    images_dir: str = 'project/images',
    workspace_dir: str = 'colmap_workspace',
    database_name: str = 'database.db',
    exhaustive_matching: bool = True,
    overwrite_database: bool = True,
    run_dense: bool = True,
    prefer_gpu: bool = True,
) -> dict:
    """Execute COLMAP sparse (and optionally dense) reconstruction using supplied intrinsics and poses.

    Args:
        cameras: Dict of camera_id -> Camera (from visualize_cameras_demo.load_cameras)
        camera_poses: Optional dict mapping camera_id -> 4x4 camera->world transformation (np.ndarray or list-like).
        images_dir: Directory containing the per-camera images (jpeg).
        workspace_dir: Base directory for COLMAP outputs (database, sparse, dense).
        database_name: SQLite database filename.
        exhaustive_matching: If True uses exhaustive_matcher; otherwise sequential matcher (future extension).
        overwrite_database: If True, delete existing database to force re-extraction.
        run_dense: If True, perform dense reconstruction steps.

    Returns:
        Dictionary with key output paths.
    """
    Path(workspace_dir).mkdir(parents=True, exist_ok=True)
    sparse_dir = Path(workspace_dir) / 'sparse'
    dense_dir = Path(workspace_dir) / 'dense'
    sparse_dir.mkdir(exist_ok=True)
    dense_dir.mkdir(exist_ok=True)

    database_path = Path(workspace_dir) / database_name

    if overwrite_database and database_path.exists():
        print(f"[INFO] Removing existing database: {database_path}")
        database_path.unlink()

    # Step 1: Write reference intrinsics & extrinsics (for traceability only)
    cameras_txt = Path(workspace_dir) / 'cameras.txt'
    images_txt = Path(workspace_dir) / 'images.txt'
    write_colmap_cameras(cameras, output_path=str(cameras_txt))
    write_colmap_images(cameras, output_path=str(images_txt), image_dir=images_dir)
    # Control Step 1: verify files and counts
    if cameras_txt.exists():
        cam_lines = [l for l in cameras_txt.read_text().splitlines() if l and not l.startswith('#')]
        print(f"[CONTROL][Step1] cameras.txt exists, non-comment lines: {len(cam_lines)}")
    else:
        print("[CONTROL][Step1][WARN] cameras.txt missing")
    if images_txt.exists():
        img_lines = [l for l in images_txt.read_text().splitlines() if l and not l.startswith('#')]
        print(f"[CONTROL][Step1] images.txt exists, non-comment lines: {len(img_lines)}")
    else:
        print("[CONTROL][Step1][WARN] images.txt missing")
    print(f"[CONTROL][Step1] Expected camera count: {len(cameras)} | Image directory: {images_dir}")

    # Step 2: Feature extraction (detect and describe keypoints)
    processed_images = []
    gpu_available = prefer_gpu
    for cam_id, cam in sorted(cameras.items()):
        image_name = f"camera_{cam_id}_rgb.jpeg"
        image_path = Path(images_dir) / image_name
        if not image_path.exists():
            print(f"[SKIP] Missing image for camera {cam_id}: {image_path}")
            continue
        # Use camera intrinsics, but set distortion to zero (images are undistorted)
        p = cam.parameters
        fx = p.focus / p.sx
        fy = p.focus / p.sy
        cx = p.cx
        cy = p.cy
        camera_params = f"{fx},{fy},{cx},{cy},0,0,0,0"  # OPENCV, zero distortion
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            image_list_file = Path(tmp) / 'image_list.txt'
            image_list_file.write_text(image_name + '\n')
            cmd_base = [
                'colmap', 'feature_extractor',
                f'--database_path={database_path}',
                f'--image_path={images_dir}',
                f'--image_list_path={image_list_file}',
                '--ImageReader.camera_model=OPENCV',
                f'--ImageReader.camera_params={camera_params}',
                '--ImageReader.single_camera=0',
            ]
            # Attempt GPU first if allowed
            attempts = []
            if gpu_available:
                attempts.append(cmd_base + ['--SiftExtraction.use_gpu=1'])
            attempts.append(cmd_base + ['--SiftExtraction.use_gpu=0'])  # CPU fallback always last
            success = False
            for attempt_cmd in attempts:
                try:
                    _run(attempt_cmd)
                    if '--SiftExtraction.use_gpu=0' in attempt_cmd:
                        if gpu_available:
                            print('[INFO] Falling back to CPU SIFT for remaining images.')
                        gpu_available = False
                    success = True
                    break
                except subprocess.CalledProcessError as e:
                    if '--SiftExtraction.use_gpu=1' in attempt_cmd:
                        print('[WARN] GPU SIFT failed for this image; will retry on CPU.')
                        gpu_available = False
                        continue
                    raise e
            if not success:
                raise RuntimeError(f'Failed to extract features for {image_name}')
            processed_images.append(image_name)

    # (Optional) Save images with features marked
    save_images_with_colmap_features(str(database_path), images_dir, str(Path(workspace_dir) / 'feature_images'))

    # Control Step 2: summarize keypoints per image
    try:
        conn2 = sqlite3.connect(str(database_path))
        cur2 = conn2.cursor()
        cur2.execute("SELECT image_id, name FROM images")
        rows = cur2.fetchall()
        total_kp = 0
        for img_id, name in rows:
            cur2.execute("SELECT data FROM keypoints WHERE image_id=?", (img_id,))
            r = cur2.fetchone()
            if r is None:
                print(f"[CONTROL][Step2][WARN] No keypoints stored for {name}")
                continue
            arr = np.frombuffer(r[0], dtype=np.float32)
            if arr.size % 6 != 0:
                print(f"[CONTROL][Step2][WARN] Malformed keypoint array for {name}, size={arr.size}")
                continue
            n = arr.size // 6
            total_kp += n
            print(f"[CONTROL][Step2] {name}: {n} keypoints")
        print(f"[CONTROL][Step2] Total keypoints across images: {total_kp}")
        conn2.close()
    except Exception as e:
        print(f"[CONTROL][Step2][ERROR] Unable to summarize keypoints: {e}")


    # Do not inject any external pose priors; let COLMAP estimate everything from images and intrinsics

    # Step 3: Feature matching (find correspondences between image pairs)
    matching_gpu_flag = '--SiftMatching.use_gpu=1' if gpu_available else '--SiftMatching.use_gpu=0'
    if exhaustive_matching:
        _run([
            'colmap', 'exhaustive_matcher',
            f'--database_path={database_path}',
            matching_gpu_flag
        ])
    else:
        _run([
            'colmap', 'exhaustive_matcher',
            f'--database_path={database_path}',
            matching_gpu_flag
        ])

    # Control Step 3: summarize matches
    try:
        conn3 = sqlite3.connect(str(database_path))
        c3 = conn3.cursor()
        c3.execute("SELECT pair_id, data FROM matches")
        pairs = c3.fetchall()
        total_pairs = len(pairs)
        total_matches = 0
        top_pair = None
        top_count = -1
        for pair_id, blob in pairs:
            arr = np.frombuffer(blob, dtype=np.uint32)
            if arr.size % 2 != 0:
                continue
            count = arr.size // 2
            total_matches += count
            if count > top_count:
                top_count = count
                id1 = pair_id >> 32
                id2 = pair_id & 0xFFFFFFFF
                top_pair = (id1, id2, count)
        print(f"[CONTROL][Step3] Match pairs: {total_pairs} | Total matches: {total_matches}")
        if top_pair:
            # Resolve names
            c3.execute("SELECT image_id, name FROM images")
            id_map = {iid: nm for iid, nm in c3.fetchall()}
            i1, i2, ct = top_pair
            print(f"[CONTROL][Step3] Strongest pair: {id_map.get(i1,'?')} <-> {id_map.get(i2,'?')} with {ct} matches")
        conn3.close()
    except Exception as e:
        print(f"[CONTROL][Step3][ERROR] Unable to summarize matches: {e}")

    # Step 4: Sparse mapping (Structure-from-Motion)
    mapper_out = sparse_dir
    mapper_cmd = [
        'colmap', 'mapper',
        f'--database_path={database_path}',
        f'--image_path={images_dir}',
        f'--output_path={mapper_out}',
        '--Mapper.num_threads=8',
        '--Mapper.min_model_size=2'
    ]
    # Remove unsupported COLMAP options for older versions
    _run(mapper_cmd)

    # Determine first model folder (COLMAP names them 0, 1, 2...)
    model_dir = None
    for cand in sorted(mapper_out.iterdir()):
        if cand.is_dir():
            model_dir = cand
            break
    if model_dir is None:
        raise RuntimeError('No sparse model produced.')
    print(f"[INFO] Using sparse model: {model_dir}")

    outputs = {
        'database': str(database_path),
        'sparse_model': str(model_dir),
    }

    # Control Step 4: summarize sparse reconstruction
    try:
        images_bin = model_dir / 'images.bin'
        points3d_bin = model_dir / 'points3D.bin'
        reg_images = 0
        points_count = 0
        if images_bin.exists():
            import struct
            with open(images_bin, 'rb') as f:
                num = struct.unpack('<Q', f.read(8))[0]
                reg_images = num
        else:
            print(f"[CONTROL][Step4][WARN] images.bin missing")
        if points3d_bin.exists():
            import struct
            with open(points3d_bin, 'rb') as f:
                num = struct.unpack('<Q', f.read(8))[0]
                points_count = num
        else:
            print(f"[CONTROL][Step4][WARN] points3D.bin missing")
        print(f"[CONTROL][Step4] Registered images: {reg_images} | 3D points: {points_count}")
    except Exception as e:
        print(f"[CONTROL][Step4][ERROR] Unable to parse sparse model: {e}")

    # Step 5: Dense workspace setup (manual, since undistortion is skipped)
    # Step 6: Workspace structure check
    if run_dense:
        # Skip COLMAP undistortion: set up COLMAP-compatible dense workspace using undistorted images
        manual_dense_dir = Path(workspace_dir) / 'dense_manual'
        manual_dense_dir.mkdir(exist_ok=True)
        # Create images/ subdir and copy undistorted images
        images_out_dir = manual_dense_dir / 'images'
        images_out_dir.mkdir(exist_ok=True)
        for cam_id in cameras:
            src = Path(images_dir) / f"camera_{cam_id}_rgb.jpeg"
            dst = images_out_dir / f"camera_{cam_id}_rgb.jpeg"
            if src.exists():
                import shutil
                shutil.copy2(src, dst)
        # Create sparse/ subdir and copy model files
        sparse_out_dir = manual_dense_dir / 'sparse'
        sparse_out_dir.mkdir(exist_ok=True)
        for fname in ['cameras.bin', 'images.bin', 'points3D.bin']:
            src = model_dir / fname
            dst = sparse_out_dir / fname
            if src.exists():
                import shutil
                shutil.copy2(src, dst)
        # Control Step 5: verify dense workspace contents
        copied_images = list(images_out_dir.glob('*.jpeg'))
        copied_sparse = list(sparse_out_dir.glob('*.bin'))
        print(f"[CONTROL][Step5] Dense workspace images copied: {len(copied_images)}")
        print(f"[CONTROL][Step5] Dense workspace sparse files copied: {[p.name for p in copied_sparse]}")
    # Step 7: Dense stereo (PatchMatch)
        _run([
            'colmap', 'patch_match_stereo',
            f'--workspace_path={manual_dense_dir}',
            '--workspace_format=COLMAP',
            '--PatchMatchStereo.geom_consistency=true'
        ])
        # Control Step 7: count depth maps
        stereo_dir = manual_dense_dir / 'stereo'
        if stereo_dir.exists():
            depth_maps = list(stereo_dir.glob('*.geometric.bin'))
            print(f"[CONTROL][Step7] Depth maps produced: {len(depth_maps)}")
        else:
            print(f"[CONTROL][Step7][WARN] Stereo directory missing: {stereo_dir}")
        # Step 8: Stereo fusion (fuse depth maps into dense point cloud)
        fused_path = manual_dense_dir / 'fused.ply'
        _run([
            'colmap', 'stereo_fuser',
            f'--workspace_path={manual_dense_dir}',
            '--workspace_format=COLMAP',
            '--input_type=geometric',
            f'--output_path={fused_path}'
        ])
        outputs['dense_workspace'] = str(manual_dense_dir)
        outputs['fused_point_cloud'] = str(fused_path)
        # Control Step 8: fused ply stats
        if fused_path.exists():
            size_bytes = fused_path.stat().st_size
            # Attempt to read first lines of PLY header for vertex count
            try:
                with open(fused_path, 'r') as fp:
                    header = []
                    for line in fp:
                        header.append(line.strip())
                        if line.strip() == 'end_header':
                            break
                vertex_line = next((l for l in header if l.startswith('element vertex')), None)
                if vertex_line:
                    parts = vertex_line.split()
                    vertex_count = parts[-1]
                    print(f"[CONTROL][Step8] Fused point cloud vertices: {vertex_count} | file size: {size_bytes} bytes")
                else:
                    print(f"[CONTROL][Step8] Fused point cloud size: {size_bytes} bytes (vertex count not found)")
            except Exception as e:
                print(f"[CONTROL][Step8][WARN] Could not parse fused.ply header: {e}")
        else:
            print(f"[CONTROL][Step8][ERROR] fused.ply not found: {fused_path}")

    print("[DONE] COLMAP reconstruction pipeline complete.")
    return outputs


def save_images_with_colmap_features(database_path, images_dir, output_dir):
    """
    For each image in the COLMAP database, overlay detected keypoints and save the result.
    Args:
        database_path: Path to COLMAP database.db
        images_dir: Directory containing input images
        output_dir: Directory to save annotated images
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(database_path))
    cur = conn.cursor()
    # Get image id, name mapping
    cur.execute("SELECT image_id, name FROM images")
    image_map = {row[0]: row[1] for row in cur.fetchall()}
    # Get keypoints for each image
    for image_id, image_name in image_map.items():
        cur.execute("SELECT data FROM keypoints WHERE image_id=?", (image_id,))
        result = cur.fetchone()
        if result is None:
            print(f"[WARN] No keypoints for {image_name}")
            continue
        # COLMAP stores keypoints as binary blob: float32 array, shape (N, 6)
        arr = np.frombuffer(result[0], dtype=np.float32)
        if arr.size % 6 != 0:
            print(f"[WARN] Keypoint array size mismatch for {image_name}")
            continue
        keypoints = arr.reshape(-1, 6)
        pts = keypoints[:, :2]  # x, y coordinates
        img_path = Path(images_dir) / image_name
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] Image not found: {img_path}")
            continue
        for x, y in pts:
            cv2.circle(img, (int(x), int(y)), 2, (0, 0, 255), -1)
        out_path = Path(output_dir) / f"{Path(image_name).stem}_features.png"
        cv2.imwrite(str(out_path), img)
        print(f"[FEATURES] Saved: {out_path}")
    conn.close()



def visualize_all_colmap_matches(database_path, images_dir, output_dir):
    """
    Visualize feature matches for all image pairs with matches in the COLMAP database.
    Args:
        database_path: Path to COLMAP database.db
        images_dir: Directory containing input images
        output_dir: Directory to save match visualizations
    """
    conn = sqlite3.connect(str(database_path))
    cur = conn.cursor()
    # Get image id, name mapping
    cur.execute("SELECT image_id, name FROM images")
    image_map = {row[0]: row[1] for row in cur.fetchall()}
    # Get all matches
    cur.execute("SELECT pair_id, data FROM matches")
    for pair_id, data in cur.fetchall():
        id1 = pair_id >> 32
        id2 = pair_id & 0xFFFFFFFF
        name1 = image_map.get(id1)
        name2 = image_map.get(id2)
        if name1 is None or name2 is None:
            continue
        matches = np.frombuffer(data, dtype=np.uint32).reshape(-1, 2)
        print(f"[MATCHES] {name1} <-> {name2}: {len(matches)} matches")
    conn.close()


if __name__ == '__main__':
    # Minimal manual test (will only run if executed directly and images exist)
    try:
        from visualize_cameras_demo import load_cameras
        cams = load_cameras('config/NA_STIN2')
        run_colmap_reconstruction(cams)
    except Exception as e:
        print(f"Self-test skipped: {e}")
