#!/usr/bin/env python3
"""
Camera Visualization Tool for STAIN 2 System

This script visualizes the 15 calibrated area cameras from the NA_STIN2 configuration,
including camera poses, field-of-view frustums, the reference plane, and workspace boundaries.

Usage:
    python visualize_cameras.py                      # Interactive visualization
    python visualize_cameras.py --export output.png  # Export static image
    python visualize_cameras.py --cameras 1,2,3      # Visualize specific cameras
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import plotly.graph_objects as go
import cv2
import torch
from inference_segmentation import run_production_inference
from lightgluestick.two_view_pipeline import TwoViewPipeline
from lightgluestick.utils import numpy_image_to_torch, batch_to_np


class CameraParameters:
    """HALCON camera intrinsic parameters."""
    def __init__(self, config_data: dict):
        params = config_data.get("CameraParameters", {})
        self.camera_type = params.get("CameraType", "area_scan_division")
        self.focus = params.get("Focus", 0.0)  # meters
        self.kappa = params.get("Kappa", 0.0)
        self.sx = params.get("Sx", 2.4e-6)  # meters per pixel
        self.sy = params.get("Sy", 2.4e-6)  # meters per pixel
        self.cx = params.get("Cx", 0.0)  # pixels
        self.cy = params.get("Cy", 0.0)  # pixels
        self.image_width = params.get("ImageWidth", 5496.0)  # pixels
        self.image_height = params.get("ImageHeight", 3672.0)  # pixels


class CameraPose:
    """HALCON camera pose (6DOF: translation + rotation)."""
    def __init__(self, config_data: dict, pose_key: str = "CameraPose"):
        pose = config_data.get(pose_key, {})
        self.trans_x = pose.get("TransX", 0.0)  # meters
        self.trans_y = pose.get("TransY", 0.0)  # meters
        self.trans_z = pose.get("TransZ", 0.0)  # meters
        self.rot_x = pose.get("RotX", 0.0)  # degrees
        self.rot_y = pose.get("RotY", 0.0)  # degrees
        self.rot_z = pose.get("RotZ", 0.0)  # degrees


class Camera:
    """Represents a calibrated camera with all its parameters."""
    def __init__(self, camera_id: int, config_path: str):
        self.id = camera_id
        self.name = f"Camera_{camera_id:02d}"
        
        with open(config_path, 'r') as f:
            config_data = json.load(f)
        
        self.parameters = CameraParameters(config_data)
        self.pose = CameraPose(config_data, "CameraPose")
        self.plane_pose = CameraPose(config_data, "PlanePose")
        
        # Physical focal lengths from HALCON calibration script
        focal_lengths = {
            1: 8, 2: 16, 3: 16, 4: 8, 5: 16, 6: 8, 7: 8, 8: 8,
            9: 8, 10: 8, 11: 16, 12: 12, 13: 12, 14: 16, 15: 12
        }
        self.focal_length_mm = focal_lengths.get(camera_id, 8)


def rotation_matrix_x(angle_rad: float) -> np.ndarray:
    """Create rotation matrix around X-axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([
        [1, 0, 0],
        [0, c, -s],
        [0, s, c]
    ])


def rotation_matrix_y(angle_rad: float) -> np.ndarray:
    """Create rotation matrix around Y-axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c]
    ])


def rotation_matrix_z(angle_rad: float) -> np.ndarray:
    """Create rotation matrix around Z-axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([
        [c, -s, 0],
        [s, c, 0],
        [0, 0, 1]
    ])


def pose_to_transformation_matrix(pose: CameraPose) -> np.ndarray:
    """
    Convert HALCON pose to 4x4 transformation matrix.
    
    HALCON rotation order: Rx→Ry→Rz (intrinsic rotations)
    The pose transforms FROM the local frame TO world (Camera_01) frame.
    
    When interpreting "Rx→Ry→Rz" as intrinsic rotations (each rotation in the
    updated frame), the matrix composition is: R = Rx * Ry * Rz (left-to-right).
    
    Args:
        pose: CameraPose object with translation and rotation (in degrees)
    
    Returns:
        4x4 transformation matrix that transforms points from local to world frame
    """
    # Convert degrees to radians
    rx_rad = np.radians(pose.rot_x)
    ry_rad = np.radians(pose.rot_y)
    rz_rad = np.radians(pose.rot_z)
    
    # Build rotation matrix: R = Rx * Ry * Rz (intrinsic rotations)
    R = rotation_matrix_x(rx_rad) @ rotation_matrix_y(ry_rad) @ rotation_matrix_z(rz_rad)
    
    # Build 4x4 transformation matrix
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [pose.trans_x, pose.trans_y, pose.trans_z]
    
    return T


def invert_transformation_matrix(T: np.ndarray) -> np.ndarray:
    """Invert a 4x4 transformation matrix."""
    T_inv = np.eye(4)
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def compute_camera_frustum(camera: Camera, frustum_depth: float = 0.5) -> Tuple[np.ndarray, List]:
    """
    Compute camera frustum geometry from intrinsic parameters.
    
    Args:
        camera: Camera object with parameters
        frustum_depth: Depth of frustum for visualization (meters)
    
    Returns:
        Tuple of (vertices in camera frame, edges list)
    """
    params = camera.parameters
    
    # Image sensor dimensions in meters
    sensor_width = params.image_width * params.sx
    sensor_height = params.image_height * params.sy
    
    # Half-widths
    half_w = sensor_width / 2.0
    half_h = sensor_height / 2.0
    
    # Camera origin
    apex = np.array([0, 0, 0])
    
    # Four corners of the image plane at frustum_depth
    # Camera coordinate system: X right, Y down, Z forward (into scene)
    corners = np.array([
        [-half_w, -half_h, frustum_depth],  # Top-left
        [half_w, -half_h, frustum_depth],   # Top-right
        [half_w, half_h, frustum_depth],    # Bottom-right
        [-half_w, half_h, frustum_depth],   # Bottom-left
    ])
    
    # Scale corners based on focal length
    if params.focus > 0:
        scale = frustum_depth / params.focus
        corners[:, :2] *= scale
    
    # Vertices: apex + 4 corners
    vertices = np.vstack([apex, corners])
    
    # Edges: apex to corners + rectangle edges
    edges = [
        (0, 1), (0, 2), (0, 3), (0, 4),  # Apex to corners
        (1, 2), (2, 3), (3, 4), (4, 1),  # Rectangle
    ]
    
    return vertices, edges


def create_coordinate_frame(size: float = 0.1) -> Tuple[np.ndarray, List[str]]:
    """
    Create coordinate frame axes (RGB = XYZ).
    
    Args:
        size: Length of each axis (meters)
    
    Returns:
        Tuple of (axis points, colors)
    """
    origin = np.array([0, 0, 0])
    x_axis = np.array([size, 0, 0])
    y_axis = np.array([0, size, 0])
    z_axis = np.array([0, 0, size])
    
    axes = np.vstack([origin, x_axis, origin, y_axis, origin, z_axis])
    colors = ['red', 'red', 'green', 'green', 'blue', 'blue']
    
    return axes, colors


def load_cameras(config_dir: str, camera_ids: Optional[List[int]] = None) -> Dict[int, Camera]:
    """
    Load camera configurations from JSON files.
    
    Args:
        config_dir: Path to config directory (e.g., config/NA_STIN2)
        camera_ids: Optional list of camera IDs to load (1-15). If None, loads all.
    
    Returns:
        Dictionary of camera_id -> Camera object
    """
    if camera_ids is None:
        camera_ids = list(range(1, 16))  # Cameras 1-15
    
    cameras = {}
    for cam_id in camera_ids:
        config_path = os.path.join(config_dir, f"ATT_CAM{cam_id:02d}.json")
        if os.path.exists(config_path):
            cameras[cam_id] = Camera(cam_id, config_path)
        else:
            print(f"Warning: Config file not found: {config_path}")
    
    return cameras


def reconstruct_cropped_images(
    image_dir: str = 'project/images/',
    roi_json_path: str = 'input_roi/roi_all.json',
    output_dir: str = 'project/images',
    camera_ids: Tuple[int, ...] = (2, 4, 5, 7, 10),
    original_size: Tuple[int, int] = (3672, 5496),  # (H, W)
) -> Dict[int, dict]:
    """Reconstruct original-size (5496x3672) images from cropped subimages using a single ROI JSON file.

    Automatically adapts to actual filenames in `image_dir` (suffix can be `_rgb`, `_seg`, etc.,
    and camera id may appear zero-padded). The output file preserves the original stem & extension.

    Args:
        image_dir: Directory containing cropped images.
        roi_json_path: Path to single JSON containing all ROI entries.
        output_dir: Directory to save reconstructed full-size images.
        camera_ids: Camera IDs to process.
        original_size: (height, width) of the original full-resolution image.

    Returns:
        Dictionary: camera_id -> { 'roi_offset_x': int, 'roi_offset_y': int, 'output_path': str }
    """
    h_full, w_full = original_size
    results: Dict[int, dict] = {}

    # Load single ROI JSON
    if not os.path.exists(roi_json_path):
        return results

    with open(roi_json_path, 'r') as f:
        roi_all = json.load(f)

    # Helper to locate actual cropped file for a camera id
    def find_cropped_file(cam_id: int) -> Optional[Path]:
        p_dir = Path(image_dir)
        # Search patterns: non-padded and zero-padded with any suffix & common extensions
        patterns = [
            f"camera_{cam_id}_*.*",
            f"camera_{cam_id:02d}_*.*",
            f"camera_{cam_id}.*",
            f"camera_{cam_id:02d}.*",
        ]
        exts_priority = ['.jpeg', '.jpg', '.png', '.tif', '.tiff']
        candidates: List[Path] = []
        for pat in patterns:
            candidates.extend(list(p_dir.glob(pat)))
        if not candidates:
            return None
        # Prefer known image extensions ordering
        candidates_sorted = sorted(candidates, key=lambda p: (exts_priority.index(p.suffix) if p.suffix in exts_priority else 999, len(p.name)))
        return candidates_sorted[0]

    for cam_id in camera_ids:
        roi_entry = roi_all.get(str(cam_id))
        if roi_entry is None:
            print(f"[reconstruct] Warning: No ROI entry for camera {cam_id}")
            continue

        roi_offset_x = int(roi_entry.get('roi_offset_x', 0))
        roi_offset_y = int(roi_entry.get('roi_offset_y', 0))

        cropped_file = find_cropped_file(cam_id)
        if cropped_file is None:
            print(f"[reconstruct] Warning: No cropped file found for camera {cam_id} in {image_dir}")
            continue

        cropped = cv2.imread(str(cropped_file), cv2.IMREAD_COLOR)
        if cropped is None:
            print(f"[reconstruct] Warning: Failed to read {cropped_file}")
            continue

        h_crop, w_crop = cropped.shape[:2]
        x_end = roi_offset_x + w_crop
        y_end = roi_offset_y + h_crop
        if roi_offset_x < 0 or roi_offset_y < 0 or x_end > w_full or y_end > h_full:
            print(f"[reconstruct] Warning: Crop for camera {cam_id} exceeds bounds; will clamp.")
            w_crop = min(w_crop, w_full - max(roi_offset_x, 0))
            h_crop = min(h_crop, h_full - max(roi_offset_y, 0))
            cropped = cropped[:h_crop, :w_crop]
            roi_offset_x = max(roi_offset_x, 0)
            roi_offset_y = max(roi_offset_y, 0)

        full = np.zeros((h_full, w_full, 3), dtype=np.uint8)
        full[roi_offset_y:roi_offset_y + h_crop, roi_offset_x:roi_offset_x + w_crop] = cropped

        # Preserve original stem & extension
        out_path = Path(output_dir) / cropped_file.name
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), full)
        print(f"[reconstruct] Camera {cam_id}: placed cropped ({w_crop}x{h_crop}) at (x={roi_offset_x}, y={roi_offset_y}) -> {out_path}")

        results[cam_id] = {
            'roi_offset_x': roi_offset_x,
            'roi_offset_y': roi_offset_y,
            'output_path': str(out_path)
        }

    return results


def create_visualization(cameras: Dict[int, Camera], 
                        show_frustums: bool = True,
                        show_axes: bool = True,
                        show_plane: bool = True,
                        frustum_depth: float = 0.5,
                        points: Optional[np.ndarray] = None,
                        point_size: int = 2,
                        max_points: int = 50000,
                        point_colors: Optional[np.ndarray] = None,
                        class_labels: Optional[np.ndarray] = None,
                        show_class_bboxes: bool = False) -> go.Figure:
    """
    Create 3D visualization of cameras.
    
    Args:
        cameras: Dictionary of camera_id -> Camera
        show_frustums: Whether to show camera frustums
        show_axes: Whether to show coordinate axes
        show_plane: Whether to show reference plane
        frustum_depth: Depth of camera frustums (meters)
    
    Additional Args:
        points: Nx3 array of 3D points in world coordinates (optional)
        point_size: Marker size for points
        max_points: Downsample threshold for visualization
        point_colors: Nx3 uint8 RGB colors aligned with points
        class_labels: N array of class indices per point (must align with points)
        show_class_bboxes: If True, draw per-class oriented bounding boxes aligned with plane normal

    Returns:
        Plotly Figure object with cameras, plane and (optionally) sparse points and class bounding boxes
    """
    fig = go.Figure()
    
    # Get plane pose from first camera (shared across all)
    if cameras:
        first_cam = next(iter(cameras.values()))
        plane_T_world = pose_to_transformation_matrix(first_cam.plane_pose)
    
    # Process each camera
    for cam_id, camera in cameras.items():
        # Get camera pose: transforms FROM camera frame TO world frame
        cam_T_world = pose_to_transformation_matrix(camera.pose)
        
        # Camera position in world frame is the translation part
        cam_pos = cam_T_world[:3, 3]
        
        # Add camera position as a marker
        fig.add_trace(go.Scatter3d(
            x=[cam_pos[0]],
            y=[cam_pos[1]],
            z=[cam_pos[2]],
            mode='markers+text',
            marker=dict(size=8, color='blue'),
            text=[camera.name],
            textposition='top center',
            name=camera.name,
            showlegend=True
        ))
        
        # Add coordinate axes
        if show_axes:
            axes, colors = create_coordinate_frame(size=0.15)
            # Transform axes to world frame
            axes_homo = np.hstack([axes, np.ones((len(axes), 1))])
            axes_world = (cam_T_world @ axes_homo.T).T[:, :3]
            
            # Draw X, Y, Z axes
            for i in range(0, len(axes_world), 2):
                fig.add_trace(go.Scatter3d(
                    x=[axes_world[i, 0], axes_world[i+1, 0]],
                    y=[axes_world[i, 1], axes_world[i+1, 1]],
                    z=[axes_world[i, 2], axes_world[i+1, 2]],
                    mode='lines',
                    line=dict(color=colors[i], width=3),
                    showlegend=False,
                    hoverinfo='skip'
                ))
        
        # Add camera frustum
        if show_frustums:
            vertices, edges = compute_camera_frustum(camera, frustum_depth)
            # Transform to world frame
            vertices_homo = np.hstack([vertices, np.ones((len(vertices), 1))])
            vertices_world = (cam_T_world @ vertices_homo.T).T[:, :3]
            
            # Draw frustum edges
            for edge in edges:
                v1, v2 = edge
                fig.add_trace(go.Scatter3d(
                    x=[vertices_world[v1, 0], vertices_world[v2, 0]],
                    y=[vertices_world[v1, 1], vertices_world[v2, 1]],
                    z=[vertices_world[v1, 2], vertices_world[v2, 2]],
                    mode='lines',
                    line=dict(color='lightblue', width=2),
                    showlegend=False,
                    hoverinfo='skip',
                    opacity=0.6
                ))
    
    # Add reference plane
    if show_plane:
        # Create a square plane mesh in its local coordinate system
        plane_size = 1.0  # meters
        plane_vertices = np.array([
            [-plane_size/2, -plane_size/2, 0],
            [plane_size/2, -plane_size/2, 0],
            [plane_size/2, plane_size/2, 0],
            [-plane_size/2, plane_size/2, 0],
        ])
        
        # Transform plane to world frame
        plane_vertices_homo = np.hstack([plane_vertices, np.ones((4, 1))])
        plane_vertices_world = (plane_T_world @ plane_vertices_homo.T).T[:, :3]
        
        # Create mesh
        fig.add_trace(go.Mesh3d(
            x=plane_vertices_world[:, 0],
            y=plane_vertices_world[:, 1],
            z=plane_vertices_world[:, 2],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color='yellow',
            opacity=0.3,
            name='Reference Plane',
            showlegend=True
        ))
    
    # Update layout
    fig.update_layout(
        title=dict(
            text=f'STAIN 2 Camera Setup Visualization ({len(cameras)} cameras)',
            x=0.5,
            xanchor='center'
        ),
        scene=dict(
            xaxis_title='X (m)',
            yaxis_title='Y (m)',
            zaxis_title='Z (m)',
            aspectmode='data',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        ),
        width=1400,
        height=1000
    )
    
    # Add sparse points if provided
    if points is not None and points.size > 0:
        pts = points
        cols = point_colors
        if pts.shape[0] > max_points:
            sel = np.random.choice(pts.shape[0], max_points, replace=False)
            pts_vis = pts[sel]
            if cols is not None and len(cols) == pts.shape[0]:
                cols_vis = cols[sel]
            else:
                cols_vis = None
        else:
            pts_vis = pts
            cols_vis = cols if (cols is not None and len(cols) == pts.shape[0]) else None
        # Prepare per-point colors (Plotly accepts list of color strings or RGB tuples in 0-255)
        marker_kwargs = dict(size=point_size, opacity=0.85)
        if cols_vis is not None:
            # Ensure RGB ordering; cols_vis assumed shape (N,3) in RGB 0-255
            # Convert to hex strings for reliability
            hex_colors = [f"#{int(c[0]):02x}{int(c[1]):02x}{int(c[2]):02x}" for c in cols_vis]
            marker_kwargs['color'] = hex_colors
        else:
            marker_kwargs['color'] = 'orange'
        fig.add_trace(go.Scatter3d(
            x=pts_vis[:, 0],
            y=pts_vis[:, 1],
            z=pts_vis[:, 2],
            mode='markers',
            marker=marker_kwargs,
            name=f'Sparse Points ({pts.shape[0]})'
        ))

        # Per-class oriented bounding boxes (aligned with plane normal, rotated within plane)
        if show_class_bboxes and class_labels is not None and class_labels.shape[0] == points.shape[0]:
            import cv2
            T_world_plane = np.linalg.inv(plane_T_world)
            class_color_map = {
                0: '#000000',
                1: '#555555',
                2: '#aaaaaa',
                -1: '#ff9900'
            }
            unique_classes = [c for c in np.unique(class_labels) if c != 0 and np.sum(class_labels == c) > 0]
            for cls in unique_classes:
                mask = (class_labels == cls)
                pts_cls_world = points[mask]
                if pts_cls_world.shape[0] < 2:
                    continue
                pts_h = np.hstack([pts_cls_world, np.ones((pts_cls_world.shape[0],1))])
                pts_local = (T_world_plane @ pts_h.T).T[:, :3]
                xy = pts_local[:, :2].astype(np.float32)
                if xy.shape[0] >= 3:
                    rect = cv2.minAreaRect(xy.reshape(-1,1,2))
                    box2d = cv2.boxPoints(rect)
                else:
                    xmin, ymin = xy.min(axis=0)
                    xmax, ymax = xy.max(axis=0)
                    box2d = np.array([[xmin,ymin],[xmax,ymin],[xmax,ymax],[xmin,ymax]], dtype=np.float32)
                z_min = float(pts_local[:,2].min())
                z_max = float(pts_local[:,2].max())
                bottom = np.hstack([box2d, np.full((4,1), z_min)])
                top    = np.hstack([box2d, np.full((4,1), z_max)])
                box8_local = np.vstack([bottom, top])
                box8_local_h = np.hstack([box8_local, np.ones((8,1))])
                box8_world = (plane_T_world @ box8_local_h.T).T[:, :3]
                tris = dict(
                    i=[0,0,4,4,5,1,2,2,3,3,0,0],
                    j=[1,2,5,6,6,2,3,7,0,4,4,7],
                    k=[2,3,6,7,1,6,7,3,4,7,7,4]
                )
                box_color = class_color_map.get(int(cls), '#00ff00')
                fig.add_trace(go.Mesh3d(
                    x=box8_world[:,0],
                    y=box8_world[:,1],
                    z=box8_world[:,2],
                    opacity=0.15,
                    color=box_color,
                    name=f'Class {cls} bbox',
                    showlegend=True,
                    **tris
                ))
                edges = [
                    (0,1),(1,2),(2,3),(3,0),
                    (4,5),(5,6),(6,7),(7,4),
                    (0,4),(1,5),(2,6),(3,7)
                ]
                for e in edges:
                    fig.add_trace(go.Scatter3d(
                        x=[box8_world[e[0],0], box8_world[e[1],0]],
                        y=[box8_world[e[0],1], box8_world[e[1],1]],
                        z=[box8_world[e[0],2], box8_world[e[1],2]],
                        mode='lines',
                        line=dict(color=box_color, width=3),
                        showlegend=False,
                        hoverinfo='skip'
                    ))
    return fig


def calculate_camera_distances_to_plane(cameras: Dict[int, Camera]) -> Dict[int, float]:
    """
    Calculate the shortest (perpendicular) distance from each camera to the reference plane.
    
    Args:
        cameras: Dictionary of camera_id -> Camera
    
    Returns:
        Dictionary mapping camera_id to distance in meters
    """
    if not cameras:
        return {}
    
    # Get plane pose from first camera (shared across all)
    first_cam = next(iter(cameras.values()))
    plane_T_world = pose_to_transformation_matrix(first_cam.plane_pose)
    
    # Extract plane normal vector (Z-axis of plane coordinate system)
    plane_normal = plane_T_world[:3, 2]  # Z-axis column
    plane_point = plane_T_world[:3, 3]   # Origin of plane in world coords
    
    distances = {}
    
    for cam_id, camera in cameras.items():
        # Get camera position in world frame
        cam_T_world = pose_to_transformation_matrix(camera.pose)
        cam_position = cam_T_world[:3, 3]
        
        # Vector from plane point to camera
        plane_to_camera = cam_position - plane_point
        
        # Perpendicular distance is the dot product with unit normal
        distance = abs(np.dot(plane_to_camera, plane_normal))
        distances[cam_id] = distance
        
        print(f"Camera {cam_id:2d}: {distance:.4f} meters from reference plane")
    
    return distances


def write_colmap_cameras(cameras: Dict[int, Camera], output_path: str = 'project/cameras.txt') -> str:
    """Write camera intrinsics to a COLMAP-style cameras.txt file.

    Format per line (OPENCV model):
    CAMERA_ID MODEL WIDTH HEIGHT fx fy cx cy k1 k2 p1 p2

    We map HALCON division model kappa -> OpenCV radial k1 using k1 = -kappa (first-order).
    Remaining coefficients (k2, p1, p2) set to 0.
    """
    from pathlib import Path
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '# CAMERA_ID MODEL WIDTH HEIGHT fx fy cx cy k1 k2 p1 p2'
    ]
    for cam_id in sorted(cameras.keys()):
        cam = cameras[cam_id]
        p = cam.parameters
        fx = p.focus / p.sx
        fy = p.focus / p.sy
        cx = p.cx
        cy = p.cy
        k1 = -p.kappa
        width = int(p.image_width)
        height = int(p.image_height)
        lines.append(f'{cam_id} OPENCV {width} {height} {fx} {fy} {cx} {cy} {k1} 0 0 0')
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'[cameras.txt] Wrote {len(cameras)} camera entries -> {output_path}')
    return output_path


def rotation_matrix_to_quaternion(R: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert 3x3 rotation matrix to quaternion (qw, qx, qy, qz)."""
    m00, m01, m02 = R[0]
    m10, m11, m12 = R[1]
    m20, m21, m22 = R[2]
    trace = m00 + m11 + m22
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (m21 - m12) * s
        qy = (m02 - m20) * s
        qz = (m10 - m01) * s
    else:
        if m00 > m11 and m00 > m22:
            s = 2.0 * np.sqrt(1.0 + m00 - m11 - m22)
            qw = (m21 - m12) / s
            qx = 0.25 * s
            qy = (m01 + m10) / s
            qz = (m02 + m20) / s
        elif m11 > m22:
            s = 2.0 * np.sqrt(1.0 + m11 - m00 - m22)
            qw = (m02 - m20) / s
            qx = (m01 + m10) / s
            qy = 0.25 * s
            qz = (m12 + m21) / s
        else:
            s = 2.0 * np.sqrt(1.0 + m22 - m00 - m11)
            qw = (m10 - m01) / s
            qx = (m02 + m20) / s
            qy = (m12 + m21) / s
            qz = 0.25 * s
    return qw, qx, qy, qz


def write_colmap_images(
    cameras: Dict[int, Camera],
    output_path: str = 'project/images.txt',
    image_dir: str = 'input_reconstructed'
) -> str:
    """Write COLMAP images.txt with world->camera extrinsics and image names.

    Format:
    # IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID IMAGE_NAME
    (blank line for POINTS2D after each image)

    Using HALCON pose which gives camera->world, we invert:
        R_cw = R (from pose_to_transformation_matrix)
        t_cw = t
        R_wc = R_cw^T
        t_wc = - R_wc * t_cw
        Quaternion from R_wc.
    """
    from pathlib import Path
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    header = '# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID IMAGE_NAME'
    lines = [header]
    for image_id, cam_id in enumerate(sorted(cameras.keys()), start=1):
        cam = cameras[cam_id]
        T_cw = pose_to_transformation_matrix(cam.pose)  # camera -> world
        R_cw = T_cw[:3, :3]
        t_cw = T_cw[:3, 3]
        R_wc = R_cw.T
        t_wc = -R_wc @ t_cw
        qw, qx, qy, qz = rotation_matrix_to_quaternion(R_wc)
        image_name = f'camera_{cam_id}_rgb.jpeg'  # matches reconstruction naming
        line = f'{image_id} {qw} {qx} {qy} {qz} {t_wc[0]} {t_wc[1]} {t_wc[2]} {cam_id} {image_name}'
        lines.append(line)
        lines.append('')  # blank POINTS2D line
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'[images.txt] Wrote {len(cameras)} image extrinsics -> {output_path}')
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description='Visualize STAIN 2 calibrated cameras',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                              # Interactive visualization of all cameras
  %(prog)s --export output.png          # Export static image
  %(prog)s --cameras 1,2,3,10           # Visualize specific cameras
  %(prog)s --no-frustums --no-plane     # Show only camera positions
    %(prog)s --run-colmap                 # Also run COLMAP sparse+dense reconstruction
    %(prog)s --run-colmap --colmap-no-dense   # Only sparse reconstruction
        """
    )
    
    parser.add_argument(
        '--config-dir',
        type=str,
        default='config/NA_STIN2',
        help='Path to config directory (default: config/NA_STIN2)'
    )
    
    parser.add_argument(
        '--cameras',
        type=str,
        help='Comma-separated list of camera IDs to visualize (e.g., 1,2,3,10). Default: all cameras'
    )
    
    parser.add_argument(
        '--export',
        type=str,
        help='Export visualization to file (e.g., output.png, output.html)'
    )
    
    parser.add_argument(
        '--no-frustums',
        action='store_true',
        help='Hide camera frustums'
    )
    
    parser.add_argument(
        '--no-axes',
        action='store_true',
        help='Hide coordinate axes'
    )
    
    parser.add_argument(
        '--no-plane',
        action='store_true',
        help='Hide reference plane'
    )
    
    parser.add_argument(
        '--frustum-depth',
        type=float,
        default=0.5,
        help='Depth of camera frustums in meters (default: 0.5)'
    )

    # COLMAP pipeline related arguments
    parser.add_argument(
        '--run-colmap',
        action='store_true',
        help='Run COLMAP reconstruction pipeline after distances are computed.'
    )
    parser.add_argument(
        '--colmap-no-dense',
        action='store_true',
        help='Skip dense reconstruction (only sparse).'
    )
    parser.add_argument(
        '--colmap-workspace',
        type=str,
        default='colmap_workspace',
        help='Workspace directory for COLMAP (default: colmap_workspace)'
    )
    parser.add_argument(
        '--colmap-use-known-extrinsics',
        action='store_true',
        help='Seed COLMAP with HALCON-derived extrinsic priors.'
    )

    # Feature & matching tuning parameters
    parser.add_argument('--lightglue-max-keypoints', type=int, default=2048,
                        help='Maximum number of keypoints for SuperPoint extraction (default: 2048)')
    parser.add_argument('--lightglue-max-lines', type=int, default=250,
                        help='Maximum number of line segments for LSD extraction (default: 250)')
    parser.add_argument('--lightglue-depth-confidence', type=float, default=0.95,
                        help='Depth confidence for adaptive matching (0.95 = fast, -1 = all layers, default: 0.95)')
    parser.add_argument('--reproj-threshold', type=float, default=5.0,
                        help='Max average reprojection error in pixels to accept a 3D point (default: 2.0)')
    
    parser.add_argument('--max-vis-points', type=int, default=50000,
                        help='Maximum number of sparse points to display (downsample if exceeded). Use -1 for all.')
    parser.add_argument('--point-size', type=int, default=2,
                        help='Marker size for sparse 3D points in visualization (default: 2)')
    
    parser.add_argument('--lightglue-roi-margin', type=int, default=50,
                        help='Shrink ROI bounding box by this many pixels on each side for feature extraction (default: 50)')
    parser.add_argument('--remove-classes', type=str, default='0',
                        help='Comma-separated semantic class indices to remove. Defined classes: 0=black(0,0,0), 1=gray85(85,85,85), 2=gray170(170,170,170). Default: 0')
    parser.add_argument('--save-class-heights', type=str, default='',
                        help='Optional JSON file path to save per-class height stats (max/min/mean perpendicular distance to plane).')
    parser.add_argument('--outlier-nb-neighbors', type=int, default=10,
                        help='Number of neighbors for statistical outlier removal per class (default: 20)')
    parser.add_argument('--outlier-std-ratio', type=float, default=0.5,
                        help='Standard deviation ratio threshold for statistical outlier removal (default: 2.0)')
    parser.add_argument('--outlier-min-points', type=int, default=10,
                        help='Minimum number of points in a class to attempt outlier removal (default: 30)')
    
    parser.add_argument('--no-outlier-filter', action='store_true',
                        help='Disable per-class statistical outlier filtering of 3D points')
    parser.add_argument('--show-class-bboxes', action='store_true',
                        help='Show oriented bounding boxes for each semantic class (aligned with plane normal)')
    
    parser.add_argument('--image-id', type=str, default='', required=True,
                        help='Optional run/image identifier. When provided, the pipeline uses per-id folders under project/runs/<image-id>/ for inputs (images_cropped, segs_cropped, roi_all.json) and outputs (images, segs, sift_features, triangulated_points, visualizations).')
    parser.add_argument('--seg-checkpoint', type=str, default='models/segmentation_deeplabv3_resnet50_v2_best.pth',
                        help='Segmentation model checkpoint to use.')
    parser.add_argument('--seg-image-size', type=int, nargs=2, default=[512,512],
                        help='Input size (H W) for segmentation inference (default: 512 512).')
    
    args = parser.parse_args()
    
    # Parse camera IDs if specified
    camera_ids = None
    if args.cameras:
        try:
            camera_ids = [int(x.strip()) for x in args.cameras.split(',')]
            print(f"Visualizing cameras: {camera_ids}")
        except ValueError:
            print(f"Error: Invalid camera IDs format: {args.cameras}")
            return 1
    
    # Load cameras
    print(f"Loading cameras from {args.config_dir}...")
    cameras = load_cameras(args.config_dir, camera_ids)
    
    if not cameras:
        print("Error: No cameras loaded!")
        return 1
    
    print(f"Loaded {len(cameras)} camera(s)")

    # Directory layout
    from pathlib import Path as _Path
    run_root = _Path(f'project/runs/{args.image_id}')
    images_cropped_dir = run_root / 'images_cropped'
    images_full_dir = run_root / 'images'
    segs_cropped_dir = run_root / 'segs_cropped'
    segs_cropped_reshaped_dir = run_root / 'segs_cropped_reshaped'
    segs_full_dir = run_root / 'segs'
    roi_json_path = run_root / 'roi_all.json'
    lightglue_root = run_root / 'lightglue_features'
    features_root = lightglue_root / 'features'
    matches_root = lightglue_root / 'matches'
    overlays_root = lightglue_root / 'overlays'
    overlay_matches_root = lightglue_root / 'overlay_matches'
    triangulated_root = run_root / 'triangulated_points'
    visualization_root = run_root / 'visualizations'

    # Ensure directories exist
    for d in [images_cropped_dir, segs_cropped_dir, segs_cropped_reshaped_dir, images_full_dir, segs_full_dir, lightglue_root, features_root, matches_root, overlays_root, overlay_matches_root, triangulated_root, visualization_root]:
        d.mkdir(parents=True, exist_ok=True)
    # ROI presence check with fallback if per-id missing
    if not roi_json_path.exists():
        fallback_roi = _Path('input_roi/roi_all.json')
        if fallback_roi.exists():
            print(f"[SETUP] Per-id ROI missing ({roi_json_path}); falling back to flat ROI {fallback_roi}")
            roi_json_path = fallback_roi
        else:
            print(f"[SETUP] ROI file not found: {roi_json_path} (create this for ROI reconstruction)")

    # Segmentation inference
    print(f"[SEG-INFER] Running segmentation inference on {images_cropped_dir} -> {segs_cropped_dir}")
    run_production_inference(
        input_dir=str(images_cropped_dir),
        output_dir=str(segs_cropped_dir),
        checkpoint=args.seg_checkpoint,
        image_size=tuple(args.seg_image_size),
        num_classes=3
    )
    for pred_path in segs_cropped_dir.glob("*_prediction.png"):
        stem = pred_path.stem.replace('_rgb_prediction','').replace('_prediction','')
        parts = stem.split('_')
        cam_id = next((p for p in parts if p.isdigit()), None)
        if cam_id is None:
            continue
        new_name = f"camera_{int(cam_id)}_seg.png"
        pred_path.rename(pred_path.parent / new_name)
        print(f"[SEG-INFER] Renamed {pred_path.name} -> {new_name}")

    # Reconstruct cropped RGB images
    reconstructed_info = reconstruct_cropped_images(
        image_dir=str(images_cropped_dir),
        roi_json_path=str(roi_json_path),
        output_dir=str(images_full_dir)
    )
    print(f"[RECONSTRUCT] Reconstructed {len(reconstructed_info)} {images_cropped_dir} -> {images_full_dir}/")

    # Resize segmentation masks
    print("[SEG-RESHAPE] Resizing segmentation masks to match cropped RGB image sizes...")
    for seg_path in segs_cropped_dir.glob("camera_*_seg.png"):
        parts = seg_path.stem.split('_')
        if len(parts) < 3 or not parts[1].isdigit():
            print(f"[SEG-RESHAPE] Skip {seg_path.name}: cannot parse camera id")
            continue
        cam_id = int(parts[1])
        # Find corresponding cropped RGB image size
        rgb_path = images_cropped_dir / f"camera_{cam_id}_rgb.jpeg"
        if not rgb_path.exists():
            print(f"[SEG-RESHAPE] Camera {cam_id}: missing camera_{cam_id}_rgb.png; skipping resize")
            continue
        rgb_img = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        seg_img = cv2.imread(str(seg_path), cv2.IMREAD_COLOR)
        if rgb_img is None or seg_img is None:
            print(f"[SEG-RESHAPE] Camera {cam_id}: failed reading rgb ({rgb_path}) or seg ({seg_path})")
            continue
        h_rgb, w_rgb = rgb_img.shape[:2]
        h_seg, w_seg = seg_img.shape[:2]
        if (h_seg, w_seg) == (h_rgb, w_rgb):
            # Already correct size, just copy
            out_path = segs_cropped_reshaped_dir / seg_path.name
            cv2.imwrite(str(out_path), seg_img)
            print(f"[SEG-RESHAPE] Camera {cam_id}: segmentation already {w_seg}x{h_seg}; copied to {out_path.name}")
            continue
        resized = cv2.resize(seg_img, (w_rgb, h_rgb), interpolation=cv2.INTER_NEAREST)
        out_path = segs_cropped_reshaped_dir / seg_path.name
        cv2.imwrite(str(out_path), resized)
        print(f"[SEG-RESHAPE] Camera {cam_id}: {w_seg}x{h_seg} -> {w_rgb}x{h_rgb} saved as {out_path.name}")

    # Reconstruct cropped segmentation images using reshaped masks
    reconstructed_info_seg = reconstruct_cropped_images(
        image_dir=str(segs_cropped_reshaped_dir),
        roi_json_path=str(roi_json_path),
        output_dir=str(segs_full_dir)
    )
    print(f"[RECONSTRUCT] Reconstructed {len(reconstructed_info_seg)} {segs_cropped_reshaped_dir} -> {segs_full_dir}/")

    # Camera distances to plane
    print("\nCamera distances to reference plane:")
    distances = calculate_camera_distances_to_plane(cameras)    

    # LightGlueStick Feature Extraction and Matching
    print(f"\n[LIGHTGLUE] Initializing LightGlueStick pipeline...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[LIGHTGLUE] Using device: {device}")
    
    # Configure LightGlueStick pipeline
    lightglue_conf = {
        'name': 'two_view_pipeline',
        'use_lines': True,
        'extractor': {
            "name": "wireframe",
            "point_extractor": {
                "name": "superpoint",
                "trainable": False,
                "dense_outputs": True,
                "max_num_keypoints": args.lightglue_max_keypoints,
                "force_num_keypoints": False,
            },
            "line_extractor": {
                "name": "lsd",
                "trainable": False,
                "max_num_lines": args.lightglue_max_lines,
                "force_num_lines": False,
                "min_length": 15,
            },
            "wireframe_params": {
                "merge_points": True,
                "merge_line_endpoints": True,
                "nms_radius": 3,
            },
        },
        'matcher': {
            'name': 'lightgluestick',
            'depth_confidence': args.lightglue_depth_confidence,
            'trainable': False,
        },
        'ground_truth': {
            'from_pose_depth': False,
        }
    }
    
    # Initialize pipeline once
    pipeline = TwoViewPipeline(lightglue_conf).to(device).eval()
    print(f"[LIGHTGLUE] Pipeline initialized successfully")
    
    # Load ROI data for cropping
    roi_path = _Path(roi_json_path)
    roi_data = None
    if roi_path.exists():
        with open(roi_path, 'r') as f:
            roi_data = json.load(f)
    margin = args.lightglue_roi_margin
    
    # Load all images and prepare ROI crops
    images_dir = images_full_dir
    image_paths = sorted(images_dir.glob('camera_*_rgb.*'))
    images = {}
    roi_rects = {}
    
    print(f"\n[LIGHTGLUE] Loading images and preparing ROI crops...")
    for img_path in image_paths:
        try:
            cam_id = int(img_path.stem.split('_')[1])
        except Exception:
            continue
        
        # Load full-size image as grayscale
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"[LIGHTGLUE] Could not read {img_path}")
            continue
        
        # Get ROI rectangle for this camera
        roi_rect = None
        if roi_data and str(cam_id) in roi_data:
            entry = roi_data[str(cam_id)]
            ox = int(entry.get('roi_offset_x', 0))
            oy = int(entry.get('roi_offset_y', 0))
            
            # Read actual cropped image dimensions from images_cropped directory
            cropped_img_path = images_cropped_dir / f"camera_{cam_id}_rgb.jpeg"
            if not cropped_img_path.exists():
                # Try alternative patterns
                for pattern in [f"camera_{cam_id}_*.jpeg", f"camera_{cam_id}_*.jpg", f"camera_{cam_id}_*.png"]:
                    matches = list(images_cropped_dir.glob(pattern))
                    if matches:
                        cropped_img_path = matches[0]
                        break
            
            if cropped_img_path.exists():
                cropped_img = cv2.imread(str(cropped_img_path), cv2.IMREAD_GRAYSCALE)
                if cropped_img is not None:
                    h_crop_original, w_crop_original = cropped_img.shape[:2]
                    
                    # Apply margin and clamp to image bounds
                    x0 = max(0, ox + margin)
                    y0 = max(0, oy + margin)
                    # Calculate end coordinates based on actual cropped image size minus margin
                    x1 = min(img.shape[1], ox + w_crop_original - margin)
                    y1 = min(img.shape[0], oy + h_crop_original - margin)
                    roi_rect = (x0, y0, x1, y1)
        
        # Crop image to ROI
        if roi_rect is not None:
            x0, y0, x1, y1 = roi_rect
            img_cropped = img[y0:y1, x0:x1]
            # Update roi_rect to use actual cropped dimensions
            h_crop, w_crop = img_cropped.shape[:2]
            roi_rect = (x0, y0, x0 + w_crop, y0 + h_crop)
        else:
            img_cropped = img
            roi_rect = (0, 0, img.shape[1], img.shape[0])
        
        images[cam_id] = img_cropped
        roi_rects[cam_id] = roi_rect
        print(f"[LIGHTGLUE] Camera {cam_id}: loaded {img.shape} -> cropped to {img_cropped.shape}")
        if roi_rect is not None:
            x0, y0, x1, y1 = roi_rect
            print(f"[LIGHTGLUE] Camera {cam_id}: ROI rect = ({x0}, {y0}, {x1}, {y1}), dimensions = {x1-x0}×{y1-y0}")
    
    # Match all image pairs
    print(f"\n[LIGHTGLUE] Matching image pairs (pairwise)...")
    cam_ids = sorted(images.keys())
    
    for i in range(len(cam_ids)):
        for j in range(i+1, len(cam_ids)):
            cam_i, cam_j = cam_ids[i], cam_ids[j]
            name_i = f"camera_{cam_i}_rgb"
            name_j = f"camera_{cam_j}_rgb"
            
            print(f"\n[LIGHTGLUE] Matching {name_i} <-> {name_j}")
            
            # Get cropped images
            img_i = images[cam_i]
            img_j = images[cam_j]
            
            # Convert to torch tensors
            torch_img_i = numpy_image_to_torch(img_i).to(device)[None]
            torch_img_j = numpy_image_to_torch(img_j).to(device)[None]
            
            # Run matching
            x = {'view0': {"image": torch_img_i}, 'view1': {"image": torch_img_j}}
            with torch.no_grad():
                pred = pipeline(x)
            
            # Convert to numpy
            pred = batch_to_np(pred)
            
            # Extract keypoints and lines (in cropped coordinates)
            keypoints_i = pred["keypoints0"]
            keypoints_j = pred["keypoints1"]
            lines_i = pred.get("lines0", np.array([]).reshape(0, 2, 2))  # Nx2x2 (start, end)
            lines_j = pred.get("lines1", np.array([]).reshape(0, 2, 2))
            
            # Extract matches
            point_matches = pred["matches0"]  # Indices (-1 = no match)
            line_matches = pred.get("line_matches0", np.array([], dtype=np.int32))  # Line match indices
            
            # Filter valid point matches
            valid_point_mask = point_matches != -1
            matched_kp_i = keypoints_i[valid_point_mask]
            matched_kp_j = keypoints_j[point_matches[valid_point_mask]]
            
            # Filter valid line matches
            valid_line_mask = line_matches != -1 if line_matches.size > 0 else np.array([], dtype=bool)
            matched_lines_i = lines_i[valid_line_mask] if valid_line_mask.size > 0 else np.array([]).reshape(0, 2, 2)
            matched_lines_j = lines_j[line_matches[valid_line_mask]] if valid_line_mask.size > 0 else np.array([]).reshape(0, 2, 2)
            
            # Convert from cropped coordinates to full-image coordinates
            roi_i = roi_rects[cam_i]
            roi_j = roi_rects[cam_j]
            offset_i = np.array([roi_i[0], roi_i[1]])
            offset_j = np.array([roi_j[0], roi_j[1]])
            
            # Keypoints in full coordinates
            keypoints_i_full = keypoints_i + offset_i
            keypoints_j_full = keypoints_j + offset_j
            matched_kp_i_full = matched_kp_i + offset_i
            matched_kp_j_full = matched_kp_j + offset_j
            
            # Lines in full coordinates
            lines_i_full = lines_i + offset_i if lines_i.size > 0 else lines_i
            lines_j_full = lines_j + offset_j if lines_j.size > 0 else lines_j
            matched_lines_i_full = matched_lines_i + offset_i if matched_lines_i.size > 0 else matched_lines_i
            matched_lines_j_full = matched_lines_j + offset_j if matched_lines_j.size > 0 else matched_lines_j
            
            # Report early exit layer if adaptive depth is enabled
            if args.lightglue_depth_confidence >= 0:
                early_exit = pred.get('early_exit_layer_idx', 'N/A')
                print(f"[LIGHTGLUE] Early exit at layer: {early_exit}")
            
            print(f"[LIGHTGLUE] {name_i}: {keypoints_i_full.shape[0]} keypoints, {lines_i_full.shape[0]} lines")
            print(f"[LIGHTGLUE] {name_j}: {keypoints_j_full.shape[0]} keypoints, {lines_j_full.shape[0]} lines")
            print(f"[LIGHTGLUE] {name_i} <-> {name_j}: {matched_kp_i_full.shape[0]} point matches, {matched_lines_i_full.shape[0]} line matches")
            
            # Save individual features (keypoints and lines) for each camera
            np.savez_compressed(features_root / f"{name_i}_features.npz",
                               keypoints=keypoints_i_full.astype(np.float32),
                               lines=lines_i_full.astype(np.float32))
            np.savez_compressed(features_root / f"{name_j}_features.npz",
                               keypoints=keypoints_j_full.astype(np.float32),
                               lines=lines_j_full.astype(np.float32))
            np.savez_compressed(matches_root / f"{name_i}_to_{name_j}_matches.npz",
                               point_matches=point_matches.astype(np.int32),
                               line_matches=line_matches.astype(np.int32) if line_matches.size > 0 else np.array([], dtype=np.int32),
                               matched_keypoints_i=matched_kp_i_full.astype(np.float32),
                               matched_keypoints_j=matched_kp_j_full.astype(np.float32),
                               matched_lines_i=matched_lines_i_full.astype(np.float32),
                               matched_lines_j=matched_lines_j_full.astype(np.float32))
            
            # Save matched points in full-image coordinates (for backwards compatibility with triangulation)
            np.savez_compressed(matches_root / f"{name_i}_to_{name_j}_matched_pts.npz",
                               pts_i=matched_kp_i_full.astype(np.float32),
                               pts_j=matched_kp_j_full.astype(np.float32))
            
            # Save visualization overlays
            # Load color images for visualization
            img_i_color_path = images_dir / f"camera_{cam_i}_rgb.jpeg"
            img_j_color_path = images_dir / f"camera_{cam_j}_rgb.jpeg"
            
            if img_i_color_path.exists() and img_j_color_path.exists():
                img_i_color = cv2.imread(str(img_i_color_path))
                img_j_color = cv2.imread(str(img_j_color_path))
                
                h1, w1 = img_i_color.shape[:2]
                h2, w2 = img_j_color.shape[:2]
                
                # Get ROI boundaries (after margin shrink) - these are in full-image coordinates
                roi_i_x0, roi_i_y0, roi_i_x1, roi_i_y1 = roi_rects[cam_i]
                roi_j_x0, roi_j_y0, roi_j_x1, roi_j_y1 = roi_rects[cam_j]
                
                # Draw point matches
                vis_points = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
                vis_points[:h1, :w1] = img_i_color.copy()
                vis_points[:h2, w1:w1+w2] = img_j_color.copy()
                
                # Draw ROI rectangles (green = boundary used for feature extraction)
                # Note: roi_rect stores (x0, y0, x1, y1) where x1,y1 are exclusive end coordinates
                cv2.rectangle(vis_points, (roi_i_x0, roi_i_y0), (roi_i_x1, roi_i_y1), (0, 255, 0), 2)
                cv2.rectangle(vis_points, (roi_j_x0 + w1, roi_j_y0), (roi_j_x1 + w1, roi_j_y1), (0, 255, 0), 2)
                
                n_draw_pts = min(100, len(matched_kp_i_full))
                for k in range(n_draw_pts):
                    pt1 = (int(matched_kp_i_full[k][0]), int(matched_kp_i_full[k][1]))
                    pt2 = (int(matched_kp_j_full[k][0] + w1), int(matched_kp_j_full[k][1]))
                    color = tuple(np.random.randint(0, 255, 3).tolist())
                    cv2.line(vis_points, pt1, pt2, color, 1)
                    cv2.circle(vis_points, pt1, 3, color, -1)
                    cv2.circle(vis_points, pt2, 3, color, -1)
                
                overlay_pts_path = overlay_matches_root / f"{name_i}_to_{name_j}_point_matches.png"
                cv2.imwrite(str(overlay_pts_path), vis_points)
                print(f"[LIGHTGLUE] Point matches overlay: {overlay_pts_path}")
                
                # Draw line matches (same color scheme as original implementation)
                if matched_lines_i_full.shape[0] > 0:
                    vis_lines = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
                    vis_lines[:h1, :w1] = img_i_color.copy()
                    vis_lines[:h2, w1:w1+w2] = img_j_color.copy()
                    
                    # Draw ROI rectangles (green = boundary used for feature extraction)
                    cv2.rectangle(vis_lines, (roi_i_x0, roi_i_y0), (roi_i_x1, roi_i_y1), (0, 255, 0), 2)
                    cv2.rectangle(vis_lines, (roi_j_x0 + w1, roi_j_y0), (roi_j_x1 + w1, roi_j_y1), (0, 255, 0), 2)
                    
                    n_draw_lines = min(100, len(matched_lines_i_full))
                    # Generate distinct colors using HSV color space (similar to seaborn's husl palette)
                    np.random.seed(42)  # For reproducible colors
                    hues = np.linspace(0, 180, n_draw_lines, endpoint=False, dtype=np.uint8)
                    np.random.shuffle(hues)
                    
                    for k in range(n_draw_lines):
                        # Generate color from HSV (full saturation and value)
                        hsv_color = np.uint8([[[hues[k], 255, 255]]])
                        bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0]
                        color = tuple(int(c) for c in bgr_color)
                        
                        # Line in image i (left side)
                        pt1_start = (int(matched_lines_i_full[k][0][0]), int(matched_lines_i_full[k][0][1]))
                        pt1_end = (int(matched_lines_i_full[k][1][0]), int(matched_lines_i_full[k][1][1]))
                        # Line in image j (right side, offset by w1)
                        pt2_start = (int(matched_lines_j_full[k][0][0] + w1), int(matched_lines_j_full[k][0][1]))
                        pt2_end = (int(matched_lines_j_full[k][1][0] + w1), int(matched_lines_j_full[k][1][1]))
                        
                        # Draw matched line segments in same color
                        cv2.line(vis_lines, pt1_start, pt1_end, color, 2, cv2.LINE_AA)
                        cv2.line(vis_lines, pt2_start, pt2_end, color, 2, cv2.LINE_AA)
                    
                    overlay_lines_path = overlay_matches_root / f"{name_i}_to_{name_j}_line_matches.png"
                    cv2.imwrite(str(overlay_lines_path), vis_lines)
                    print(f"[LIGHTGLUE] Line matches overlay: {overlay_lines_path}")
    
    print(f"\n[LIGHTGLUE] Features saved in {features_root}/")
    print(f"[LIGHTGLUE] Matches saved in {matches_root}/")
    print(f"[LIGHTGLUE] Match overlays saved in {overlay_matches_root}/")
    
    # ========== Triangulation (unchanged) ==========
    print("\n[TRIANGULATION] Triangulating 3D points for each image pair...")
    triangulated_dir = triangulated_root
    triangulated_dir.mkdir(exist_ok=True)
    
    # Build image_names list from cam_ids for triangulation loop
    image_names = [f"camera_{cam_id}_rgb" for cam_id in sorted(cam_ids)]
    # Load segmentation (semantic color) images for color assignment
    seg_dir = segs_full_dir
    seg_images: Dict[int, np.ndarray] = {}
    if seg_dir.exists():
        for seg_path in seg_dir.glob('camera_*_seg.*'):
            parts = seg_path.stem.split('_')
            if len(parts) < 3 or not parts[1].isdigit():
                continue
            cam_id = int(parts[1])
            seg_img = cv2.imread(str(seg_path), cv2.IMREAD_COLOR)
            if seg_img is not None:
                seg_images[cam_id] = seg_img
        print(f"[SEG] Loaded {len(seg_images)} segmentation images for semantic coloring.")
    else:
        print("[SEG] Segmentation directory not found; points will use default color.")
    # Function to sample semantic color given camera id and pixel coordinate
    def sample_semantic_color(cam_id: int, pt: np.ndarray) -> np.ndarray:
        seg = seg_images.get(cam_id)
        if seg is None:
            return np.array([255, 165, 0])  # orange fallback
        x, y = int(round(pt[0])), int(round(pt[1]))
        if y < 0 or x < 0 or y >= seg.shape[0] or x >= seg.shape[1]:
            return np.array([255, 165, 0])
        # seg stored as BGR by OpenCV; convert to RGB
        b,g,r = seg[y, x]
        return np.array([r,g,b])
    # Map RGB to class index
    def color_to_class(rgb: np.ndarray) -> int:
        if rgb[0] == 0 and rgb[1] == 0 and rgb[2] == 0:
            return 0
        if rgb[0] == 85 and rgb[1] == 85 and rgb[2] == 85:
            return 1
        if rgb[0] == 170 and rgb[1] == 170 and rgb[2] == 170:
            return 2
        return -1  # other / unknown
    # Parse classes to remove
    try:
        remove_classes = set(int(x.strip()) for x in args.remove_classes.split(','))
    except Exception:
        print(f"[classes] Failed parsing --remove-classes '{args.remove_classes}', defaulting to {{0}}")
        remove_classes = {0}
    for i in range(len(image_names)):
        for j in range(i+1, len(image_names)):
            name_i, name_j = image_names[i], image_names[j]
            # Load matched pixel coordinates
            matched_pts_path = matches_root / f"{name_i}_to_{name_j}_matched_pts.npz"
            if not matched_pts_path.exists():
                print(f"[TRIANGULATION] Skipping {name_i} <-> {name_j}: no matched points file")
                continue
            data = np.load(matched_pts_path)
            pts_i = data['pts_i']
            pts_j = data['pts_j']
            if pts_i.shape[0] == 0 or pts_j.shape[0] == 0:
                print(f"[TRIANGULATION] Skipping {name_i} <-> {name_j}: no matches")
                continue
            # Get camera parameters
            cam_id_i = int(name_i.split('_')[1])
            cam_id_j = int(name_j.split('_')[1])
            cam_i = cameras.get(cam_id_i)
            cam_j = cameras.get(cam_id_j)
            if cam_i is None or cam_j is None:
                print(f"[TRIANGULATION] Skipping {name_i} <-> {name_j}: missing camera parameters")
                continue
            # Build intrinsic matrix K
            p_i = cam_i.parameters
            K_i = np.array([
                [p_i.focus / p_i.sx, 0, p_i.cx],
                [0, p_i.focus / p_i.sy, p_i.cy],
                [0, 0, 1]
            ])
            p_j = cam_j.parameters
            K_j = np.array([
                [p_j.focus / p_j.sx, 0, p_j.cx],
                [0, p_j.focus / p_j.sy, p_j.cy],
                [0, 0, 1]
            ])
            # Get R, t from pose (camera->world), invert to world->camera
            def get_R_t(cam):
                T_cw = pose_to_transformation_matrix(cam.pose)
                R_cw = T_cw[:3, :3]
                t_cw = T_cw[:3, 3]
                R_wc = R_cw.T
                t_wc = -R_wc @ t_cw
                return R_wc, t_wc
            R_i, t_i = get_R_t(cam_i)
            R_j, t_j = get_R_t(cam_j)
            # Build projection matrices
            P_i = K_i @ np.hstack((R_i, t_i.reshape(3,1)))
            P_j = K_j @ np.hstack((R_j, t_j.reshape(3,1)))
            # Triangulate
            pts_3d_h = cv2.triangulatePoints(P_i, P_j, pts_i.T, pts_j.T)
            pts_3d = (pts_3d_h[:3] / pts_3d_h[3]).T  # Nx3
            # Filter by reprojection error
            reproj_errors = []
            filtered_pts_3d = []
            filtered_idx = []
            filtered_colors = []
            filtered_classes = []
            threshold = args.reproj_threshold  # pixels
            for k in range(pts_3d.shape[0]):
                pt3d_h = np.append(pts_3d[k], 1)
                reproj_i = P_i @ pt3d_h
                reproj_i = reproj_i[:2] / reproj_i[2]
                error_i = np.linalg.norm(reproj_i - pts_i[k])
                reproj_j = P_j @ pt3d_h
                reproj_j = reproj_j[:2] / reproj_j[2]
                error_j = np.linalg.norm(reproj_j - pts_j[k])
                error = (error_i + error_j) / 2.0
                reproj_errors.append(error)
                if error < threshold:
                    filtered_pts_3d.append(pts_3d[k])
                    filtered_idx.append(k)
                    # Assign semantic color from first image's segmentation (could blend later)
                    color_rgb = sample_semantic_color(cam_id_i, pts_i[k])
                    filtered_colors.append(color_rgb)
                    filtered_classes.append(color_to_class(color_rgb))
            filtered_pts_3d = np.array(filtered_pts_3d)
            reproj_errors = np.array(reproj_errors)
            filtered_colors = np.array(filtered_colors, dtype=np.uint8)
            filtered_classes = np.array(filtered_classes, dtype=np.int32)
            # Remove points whose class is in remove_classes
            if filtered_classes.size > 0:
                keep_mask = ~np.isin(filtered_classes, list(remove_classes))
                removed = filtered_classes.shape[0] - keep_mask.sum()
                if removed > 0:
                    filtered_pts_3d = filtered_pts_3d[keep_mask]
                    filtered_colors = filtered_colors[keep_mask]
                    filtered_classes = filtered_classes[keep_mask]
                    filtered_idx = np.array(filtered_idx)[keep_mask].tolist()
                    print(f"[TRIANGULATION] {name_i} <-> {name_j}: removed {removed} points from classes {sorted(remove_classes)}")
            np.savez_compressed(triangulated_dir / f"{name_i}_to_{name_j}_triangulated.npz",
                               pts_3d=filtered_pts_3d,
                               reproj_errors=reproj_errors,
                               filtered_idx=np.array(filtered_idx),
                               colors=filtered_colors,
                               classes=filtered_classes)
            print(f"[TRIANGULATION] {name_i} <-> {name_j}: {filtered_pts_3d.shape[0]} points (error < {threshold}) saved with colors to {triangulated_dir / f'{name_i}_to_{name_j}_triangulated.npz'}")

    # Save all triangulated points as a single PLY file
    print("\n[PLY] Saving all triangulated points to sparse_points.ply ...")
    import open3d as o3d
    all_points = []
    all_colors = []
    all_classes = []
    for npz_file in triangulated_dir.glob("*_triangulated.npz"):
        data = np.load(npz_file)
        pts = data['pts_3d']
        if pts.shape[0] > 0:
            all_points.append(pts)
            if 'colors' in data and data['colors'].shape[0] == pts.shape[0]:
                all_colors.append(data['colors'])
            else:
                # fallback orange
                all_colors.append(np.tile(np.array([[255,165,0]], dtype=np.uint8), (pts.shape[0],1)))
            if 'classes' in data and data['classes'].shape[0] == pts.shape[0]:
                all_classes.append(data['classes'])
            else:
                all_classes.append(np.full((pts.shape[0],), -1, dtype=np.int32))
    if all_points:
        # Stack points (Nx3) and colors (Nx3). For classes we need a flat 1D array, so use concatenate instead of vstack.
        all_points = np.vstack(all_points)
        all_colors = np.vstack(all_colors) if all_colors else None
        all_classes = np.concatenate(all_classes) if all_classes else None
        # Per-class outlier removal
        if not args.no_outlier_filter and all_classes is not None:
            import open3d as o3d
            unique_classes = np.unique(all_classes)
            kept_points = []
            kept_colors = []
            kept_classes = []
            print(f"[OUTLIER] Starting per-class filtering over classes: {unique_classes.tolist()}")
            for cls in unique_classes:
                cls_mask = (all_classes == cls)
                pts_cls = all_points[cls_mask]
                cols_cls = all_colors[cls_mask] if all_colors is not None else None
                count_cls = pts_cls.shape[0]
                if count_cls == 0:
                    continue
                if count_cls < args.outlier_min_points:
                    # Skip filtering, keep all
                    kept_points.append(pts_cls)
                    if cols_cls is not None: kept_colors.append(cols_cls)
                    kept_classes.append(np.full((count_cls,), cls, dtype=np.int32))
                    print(f"[OUTLIER] Class {cls}: {count_cls} points (< min {args.outlier_min_points}), skip filter")
                    continue
                # Build Open3D cloud for class
                pcd_cls = o3d.geometry.PointCloud()
                pcd_cls.points = o3d.utility.Vector3dVector(pts_cls)
                # optional color assignment for debugging
                if cols_cls is not None:
                    pcd_cls.colors = o3d.utility.Vector3dVector(cols_cls.astype(np.float32)/255.0)
                cl, ind = pcd_cls.remove_statistical_outlier(nb_neighbors=args.outlier_nb_neighbors,
                                                            std_ratio=args.outlier_std_ratio)
                kept = pts_cls[ind]
                kept_points.append(kept)
                if cols_cls is not None:
                    kept_colors.append(cols_cls[ind])
                kept_classes.append(np.full((kept.shape[0],), cls, dtype=np.int32))
                removed_cls = count_cls - kept.shape[0]
                print(f"[OUTLIER] Class {cls}: {count_cls} -> {kept.shape[0]} points (removed {removed_cls})")
            # Concatenate filtered results
            all_points = np.vstack(kept_points) if kept_points else all_points
            if all_colors is not None and kept_colors:
                all_colors = np.vstack(kept_colors)
            if kept_classes:
                # Flatten kept class subsets back into a single 1D array
                all_classes = np.concatenate(kept_classes)
        # Write cleaned (or original if disabled) PLY
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(all_points)
        if all_colors is not None:
            # Open3D expects float colors in [0,1]
            pcd.colors = o3d.utility.Vector3dVector(all_colors.astype(np.float32)/255.0)
        ply_name = "sparse_points_clean.ply" if not args.no_outlier_filter else "sparse_points.ply"
        o3d.io.write_point_cloud(str(triangulated_dir / ply_name), pcd)
        print(f"[PLY] Saved {all_points.shape[0]} points to {triangulated_dir / ply_name}")

        # Per-class max distance toward cameras
        first_cam = next(iter(cameras.values()))
        plane_T_world = pose_to_transformation_matrix(first_cam.plane_pose)
        plane_point = plane_T_world[:3, 3]
        plane_normal = plane_T_world[:3, 2]
        cam_positions = np.array([pose_to_transformation_matrix(cam.pose)[:3, 3] for cam in cameras.values()])
        avg_dir = np.mean(cam_positions - plane_point, axis=0)
        if np.dot(avg_dir, plane_normal) < 0:
            plane_normal = -plane_normal
        if all_classes is not None:
            class_max_distances = {}
            for cls in np.unique(all_classes):
                pts_cls = all_points[all_classes == cls]
                if pts_cls.shape[0] == 0:
                    continue
                vecs = pts_cls - plane_point
                dists_signed = np.dot(vecs, plane_normal)
                class_max_distances[int(cls)] = {
                    'count': int(pts_cls.shape[0]),
                    'max_distance_toward_cameras': float(np.max(dists_signed))
                }
            print('[DISTANCE] Per-class max perpendicular distance toward cameras (meters):')
            for cls, stats in sorted(class_max_distances.items()):
                print(f"  Class {cls}: count={stats['count']} max={stats['max_distance_toward_cameras']:.4f}")
            if args.save_class_heights:
                import json as _json
                save_path = _Path(args.save_class_heights)
                if not save_path.is_absolute():
                    save_path = triangulated_root / save_path.name
                save_path.parent.mkdir(parents=True, exist_ok=True)
                with open(save_path, 'w') as f_js:
                    _json.dump(class_max_distances, f_js, indent=2)
                print(f"[DISTANCE] Saved max distances -> {save_path}")
    else:
        print("[PLY] No points to save.")


    # Create visualization
    print("Creating visualization with sparse points...")
    points_array = all_points if isinstance(all_points, np.ndarray) else None
    fig = create_visualization(
        cameras,
        show_frustums=not args.no_frustums,
        show_axes=not args.no_axes,
        show_plane=not args.no_plane,
        frustum_depth=args.frustum_depth,
        points=points_array,
        point_size=args.point_size,
        max_points=(args.max_vis_points if args.max_vis_points != -1 else 10**9),
        point_colors=(all_colors if isinstance(all_colors, np.ndarray) else None),
        class_labels=(all_classes if isinstance(all_classes, np.ndarray) else None),
        show_class_bboxes=args.show_class_bboxes
    )

    # Export or show final visualization
    if args.export:
        print(f"Exporting to {args.export}...")
        export_path = _Path(args.export)
        if not export_path.is_absolute():
            export_path = visualization_root / export_path.name
        export_path.parent.mkdir(parents=True, exist_ok=True)
        if export_path.suffix == '.html':
            fig.write_html(str(export_path))
        else:
            fig.write_image(str(export_path), width=1400, height=1000)
        print(f"Saved to {export_path}")
    else:
        print("Opening interactive visualization in browser...")
        fig.show()

    return 0


if __name__ == '__main__':
    exit(main())

