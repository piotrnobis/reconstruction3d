#!/usr/bin/env python3
"""
Example usage of the 3D reconstruction system.
"""

import os
import sys
import numpy as np

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.camera import CameraManager, CameraIntrinsics, CameraPose
from src.segmentation import SegmentationProcessor
from src.reconstruction import Reconstruction3D
import yaml


def create_custom_camera_setup():
    """Example of creating custom camera parameters programmatically."""
    print("Creating custom camera setup...")
    
    # Define camera intrinsics
    intrinsics = CameraIntrinsics(
        fx=850.0, fy=850.0, cx=320.0, cy=240.0,
        width=640, height=480,
        distortion=np.array([0.1, -0.2, 0.0, 0.0, 0.0])
    )
    
    # Create poses for cameras in a circular arrangement
    num_cameras = 6
    radius = 3.0
    height = 1.0
    
    camera_params_dir = "../data/custom_cameras"
    os.makedirs(camera_params_dir, exist_ok=True)
    
    for i in range(num_cameras):
        camera_id = f"camera_{i:02d}"
        
        # Save intrinsics
        intrinsics_path = os.path.join(camera_params_dir, f"{camera_id}_intrinsics.json")
        intrinsics.to_json(intrinsics_path)
        
        # Create pose
        angle = i * (2 * np.pi / num_cameras)
        x = radius * np.cos(angle)
        z = radius * np.sin(angle)
        y = height
        
        # Camera position
        translation = np.array([x, y, z])
        
        # Camera looking at origin with slight downward tilt
        target = np.array([0, -0.5, 0])  # Look slightly below origin
        forward = (target - translation)
        forward = forward / np.linalg.norm(forward)
        
        up = np.array([0, 1, 0])
        right = np.cross(forward, up)
        right = right / np.linalg.norm(right)
        up = np.cross(right, forward)
        
        # Create rotation matrix
        rotation = np.column_stack([right, up, -forward])
        
        pose = CameraPose(rotation, translation)
        pose_path = os.path.join(camera_params_dir, f"{camera_id}_pose.json")
        pose.to_json(pose_path)
        
        print(f"Created camera {camera_id} at position [{x:.2f}, {y:.2f}, {z:.2f}]")


def run_reconstruction_example():
    """Example of running reconstruction with custom parameters."""
    print("Running reconstruction example...")
    
    # Custom configuration
    config = {
        'input': {
            'images_path': '../data/images',
            'camera_params_path': '../data/camera_params'
        },
        'output': {
            'path': '../output/example',
            'point_cloud_format': 'ply',
            'mesh_format': 'obj'
        },
        'reconstruction': {
            'feature_detector': 'ORB',
            'max_features': 3000,
            'matcher_type': 'BF',
            'match_ratio_threshold': 0.75,
            'use_bundle_adjustment': False,
            'statistical_outlier_removal': True,
            'voxel_downsampling': True,
            'voxel_size': 0.02,
            'generate_mesh': True,
            'poisson_depth': 8
        },
        'visualization': {
            'show_point_cloud': False,
            'show_mesh': False,
            'save_intermediate_results': True
        }
    }
    
    # Create output directory
    os.makedirs(config['output']['path'], exist_ok=True)
    
    # Run reconstruction
    reconstruction = Reconstruction3D(config)
    success = reconstruction.run_reconstruction()
    
    if success:
        stats = reconstruction.get_reconstruction_stats()
        print(f"Reconstruction successful!")
        print(f"Generated {stats.get('num_points', 0)} 3D points")
        if 'num_vertices' in stats:
            print(f"Generated mesh with {stats['num_vertices']} vertices")
    else:
        print("Reconstruction failed!")
    
    return success


def analyze_segmentation_images():
    """Example of analyzing segmentation images."""
    print("Analyzing segmentation images...")
    
    processor = SegmentationProcessor('../data/images')
    
    # Get available cameras
    cameras = processor.get_available_cameras()
    print(f"Found {len(cameras)} cameras with segmentation images")
    
    # Analyze each image
    for camera_id in cameras:
        print(f"\nAnalyzing {camera_id}:")
        
        # Get foreground mask
        mask = processor.get_segmentation_mask(camera_id)
        if mask is not None:
            foreground_pixels = np.sum(mask > 0)
            total_pixels = mask.shape[0] * mask.shape[1]
            coverage = foreground_pixels / total_pixels * 100
            print(f"  Foreground coverage: {coverage:.1f}%")
            
            # Extract features
            keypoints, descriptors = processor.extract_features_from_mask(
                camera_id, mask, 'ORB', 1000
            )
            print(f"  Features detected: {len(keypoints)}")
    
    # Get class colors
    colors = processor.get_class_colors()
    print(f"\nFound {len(colors)} unique colors/classes:")
    for color, class_id in colors.items():
        print(f"  Class {class_id}: RGB{color}")


def create_visualization_script():
    """Create a script for visualizing results."""
    script_content = '''#!/usr/bin/env python3
"""
Visualization script for 3D reconstruction results.
"""

import open3d as o3d
import argparse
import os

def visualize_point_cloud(filepath):
    """Visualize point cloud file."""
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return
    
    print(f"Loading point cloud: {filepath}")
    pcd = o3d.io.read_point_cloud(filepath)
    
    print(f"Point cloud has {len(pcd.points)} points")
    
    # Visualize
    o3d.visualization.draw_geometries([pcd])

def visualize_mesh(filepath):
    """Visualize mesh file."""
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return
    
    print(f"Loading mesh: {filepath}")
    mesh = o3d.io.read_triangle_mesh(filepath)
    
    print(f"Mesh has {len(mesh.vertices)} vertices and {len(mesh.triangles)} triangles")
    
    # Compute normals for better visualization
    mesh.compute_vertex_normals()
    
    # Visualize
    o3d.visualization.draw_geometries([mesh])

def main():
    parser = argparse.ArgumentParser(description='Visualize 3D reconstruction results')
    parser.add_argument('filepath', help='Path to point cloud or mesh file')
    parser.add_argument('--type', choices=['auto', 'pointcloud', 'mesh'], 
                       default='auto', help='File type')
    
    args = parser.parse_args()
    
    # Auto-detect file type
    if args.type == 'auto':
        ext = os.path.splitext(args.filepath)[1].lower()
        if ext in ['.ply', '.pcd', '.xyz']:
            args.type = 'pointcloud'
        elif ext in ['.obj', '.stl', '.off']:
            args.type = 'mesh'
        else:
            print(f"Unknown file extension: {ext}")
            return
    
    # Visualize
    if args.type == 'pointcloud':
        visualize_point_cloud(args.filepath)
    elif args.type == 'mesh':
        visualize_mesh(args.filepath)

if __name__ == '__main__':
    main()
'''
    
    with open('../visualize_results.py', 'w') as f:
        f.write(script_content)
    
    # Make executable
    os.chmod('../visualize_results.py', 0o755)
    print("Created visualization script: visualize_results.py")


def main():
    print("3D Reconstruction Example Usage")
    print("=" * 40)
    
    # Create custom camera setup
    create_custom_camera_setup()
    
    # Analyze segmentation images
    analyze_segmentation_images()
    
    # Run reconstruction example
    run_reconstruction_example()
    
    # Create visualization script
    create_visualization_script()
    
    print("\nExample completed!")
    print("Check the output directory for results.")


if __name__ == '__main__':
    main()
'''