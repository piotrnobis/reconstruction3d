#!/usr/bin/env python3
"""
Visualization script for 3D reconstruction results.
"""

import open3d as o3d
import argparse
import os
import numpy as np


def visualize_point_cloud(filepath):
    """Visualize point cloud file."""
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return
    
    print(f"Loading point cloud: {filepath}")
    pcd = o3d.io.read_point_cloud(filepath)
    
    if len(pcd.points) == 0:
        print("Point cloud is empty!")
        return
    
    print(f"Point cloud has {len(pcd.points)} points")
    
    # Add coordinate frame for reference
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
    
    # Visualize
    print("Opening visualization window...")
    print("Controls:")
    print("- Mouse: Rotate view")
    print("- Mouse wheel: Zoom")
    print("- Ctrl+Mouse: Pan")
    print("- Press 'q' or close window to exit")
    
    o3d.visualization.draw_geometries([pcd, coordinate_frame], 
                                    window_name="3D Point Cloud Visualization")


def visualize_mesh(filepath):
    """Visualize mesh file."""
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return
    
    print(f"Loading mesh: {filepath}")
    mesh = o3d.io.read_triangle_mesh(filepath)
    
    if len(mesh.vertices) == 0:
        print("Mesh is empty!")
        return
    
    print(f"Mesh has {len(mesh.vertices)} vertices and {len(mesh.triangles)} triangles")
    
    # Compute normals for better visualization
    mesh.compute_vertex_normals()
    
    # Color the mesh
    if not mesh.has_vertex_colors():
        # Create gradient coloring based on Z coordinate
        vertices = np.asarray(mesh.vertices)
        z_coords = vertices[:, 2]
        z_min, z_max = z_coords.min(), z_coords.max()
        
        # Normalize Z coordinates to [0, 1]
        if z_max > z_min:
            z_normalized = (z_coords - z_min) / (z_max - z_min)
        else:
            z_normalized = np.zeros_like(z_coords)
        
        # Create color map (blue to red)
        colors = np.zeros((len(vertices), 3))
        colors[:, 0] = z_normalized      # Red component
        colors[:, 2] = 1 - z_normalized  # Blue component
        colors[:, 1] = 0.3               # Green component
        
        mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    
    # Add coordinate frame for reference
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
    
    # Visualize
    print("Opening visualization window...")
    print("Controls:")
    print("- Mouse: Rotate view")
    print("- Mouse wheel: Zoom")
    print("- Ctrl+Mouse: Pan")
    print("- Press 'q' or close window to exit")
    
    o3d.visualization.draw_geometries([mesh, coordinate_frame], 
                                    window_name="3D Mesh Visualization")


def visualize_both(pc_filepath, mesh_filepath):
    """Visualize both point cloud and mesh together."""
    geometries = []
    
    # Load point cloud
    if os.path.exists(pc_filepath):
        pcd = o3d.io.read_point_cloud(pc_filepath)
        if len(pcd.points) > 0:
            # Make points slightly larger for visibility
            pcd.colors = o3d.utility.Vector3dVector(
                np.tile([1.0, 0.0, 0.0], (len(pcd.points), 1))  # Red points
            )
            geometries.append(pcd)
            print(f"Loaded point cloud with {len(pcd.points)} points")
        else:
            print("Point cloud is empty")
    else:
        print(f"Point cloud file not found: {pc_filepath}")
    
    # Load mesh
    if os.path.exists(mesh_filepath):
        mesh = o3d.io.read_triangle_mesh(mesh_filepath)
        if len(mesh.vertices) > 0:
            mesh.compute_vertex_normals()
            # Make mesh semi-transparent
            mesh.paint_uniform_color([0.7, 0.7, 0.7])
            geometries.append(mesh)
            print(f"Loaded mesh with {len(mesh.vertices)} vertices")
        else:
            print("Mesh is empty")
    else:
        print(f"Mesh file not found: {mesh_filepath}")
    
    if not geometries:
        print("No valid geometries to display")
        return
    
    # Add coordinate frame
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
    geometries.append(coordinate_frame)
    
    # Visualize
    print("Opening visualization window...")
    print("Red points: Original point cloud")
    print("Gray mesh: Reconstructed surface")
    print("Coordinate frame: X=Red, Y=Green, Z=Blue")
    
    o3d.visualization.draw_geometries(geometries, 
                                    window_name="3D Reconstruction Results")


def main():
    parser = argparse.ArgumentParser(description='Visualize 3D reconstruction results')
    parser.add_argument('filepath', nargs='?', help='Path to point cloud or mesh file')
    parser.add_argument('--type', choices=['auto', 'pointcloud', 'mesh', 'both'], 
                       default='auto', help='File type or visualization mode')
    parser.add_argument('--output-dir', default='output', 
                       help='Output directory (used with --type both)')
    
    args = parser.parse_args()
    
    # Handle different modes
    if args.type == 'both':
        # Visualize both point cloud and mesh from output directory
        pc_file = os.path.join(args.output_dir, 'reconstruction.ply')
        mesh_file = os.path.join(args.output_dir, 'reconstruction_mesh.obj')
        visualize_both(pc_file, mesh_file)
        return
    
    if not args.filepath:
        # Default: try to visualize results from output directory
        output_dir = args.output_dir
        pc_file = os.path.join(output_dir, 'reconstruction.ply')
        mesh_file = os.path.join(output_dir, 'reconstruction_mesh.obj')
        
        if os.path.exists(pc_file) or os.path.exists(mesh_file):
            print("No file specified, visualizing results from output directory...")
            visualize_both(pc_file, mesh_file)
        else:
            print("No reconstruction results found.")
            print("Run 'python run_reconstruction.py' first to generate results.")
            print("Or specify a file path: python visualize_results.py <file>")
        return
    
    # Auto-detect file type
    if args.type == 'auto':
        ext = os.path.splitext(args.filepath)[1].lower()
        if ext in ['.ply', '.pcd', '.xyz']:
            args.type = 'pointcloud'
        elif ext in ['.obj', '.stl', '.off']:
            args.type = 'mesh'
        else:
            print(f"Unknown file extension: {ext}")
            print("Supported formats:")
            print("  Point clouds: .ply, .pcd, .xyz")
            print("  Meshes: .obj, .stl, .off")
            return
    
    # Visualize specific file
    if args.type == 'pointcloud':
        visualize_point_cloud(args.filepath)
    elif args.type == 'mesh':
        visualize_mesh(args.filepath)


if __name__ == '__main__':
    main()