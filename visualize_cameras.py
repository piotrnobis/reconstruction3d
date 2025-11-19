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


def create_visualization(cameras: Dict[int, Camera], 
                        show_frustums: bool = True,
                        show_axes: bool = True,
                        show_plane: bool = True,
                        frustum_depth: float = 0.5) -> go.Figure:
    """
    Create 3D visualization of cameras.
    
    Args:
        cameras: Dictionary of camera_id -> Camera
        show_frustums: Whether to show camera frustums
        show_axes: Whether to show coordinate axes
        show_plane: Whether to show reference plane
        frustum_depth: Depth of camera frustums (meters)
    
    Returns:
        Plotly Figure object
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
    
    return fig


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
    
    # Create visualization
    print("Creating visualization...")
    fig = create_visualization(
        cameras,
        show_frustums=not args.no_frustums,
        show_axes=not args.no_axes,
        show_plane=not args.no_plane,
        frustum_depth=args.frustum_depth
    )
    
    # Export or show
    if args.export:
        print(f"Exporting to {args.export}...")
        if args.export.endswith('.html'):
            fig.write_html(args.export)
        else:
            # Requires kaleido for static image export
            fig.write_image(args.export, width=1400, height=1000)
        print(f"Saved to {args.export}")
    else:
        print("Opening interactive visualization in browser...")
        fig.show()
    
    return 0


if __name__ == '__main__':
    exit(main())

