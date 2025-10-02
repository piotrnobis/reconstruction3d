#!/usr/bin/env python3
"""
Main script to run 3D reconstruction from semantic segmentation images.
"""

import argparse
import yaml
import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.reconstruction import Reconstruction3D
from src.camera import CameraManager
from src.segmentation import SegmentationProcessor


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description='Run 3D reconstruction from semantic segmentation')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--images', type=str, 
                       help='Path to segmentation images directory (overrides config)')
    parser.add_argument('--camera-params', type=str,
                       help='Path to camera parameters directory (overrides config)')
    parser.add_argument('--output', type=str,
                       help='Output directory (overrides config)')
    parser.add_argument('--create-examples', action='store_true',
                       help='Create example data files')
    parser.add_argument('--visualize', action='store_true',
                       help='Show visualization after reconstruction')
    parser.add_argument('--stats', action='store_true',
                       help='Print reconstruction statistics')
    
    args = parser.parse_args()
    
    # Load configuration
    config_path = args.config
    if not os.path.exists(config_path):
        print(f"Configuration file not found: {config_path}")
        return 1
    
    config = load_config(config_path)
    
    # Override config with command line arguments
    if args.images:
        config['input']['images_path'] = args.images
    if args.camera_params:
        config['input']['camera_params_path'] = args.camera_params
    if args.output:
        config['output']['path'] = args.output
    
    # Create example data if requested
    if args.create_examples:
        print("Creating example data...")
        
        # Create example camera parameters
        camera_manager = CameraManager(config['input']['camera_params_path'])
        camera_manager.create_example_camera_files()
        
        # Create example segmentation images
        segmentation_processor = SegmentationProcessor(config['input']['images_path'])
        segmentation_processor.create_example_segmentation_images()
        
        print("Example data created successfully!")
        print(f"Camera parameters: {config['input']['camera_params_path']}")
        print(f"Segmentation images: {config['input']['images_path']}")
        return 0
    
    # Initialize and run reconstruction
    print("Initializing 3D reconstruction...")
    print(f"Images path: {config['input']['images_path']}")
    print(f"Camera params path: {config['input']['camera_params_path']}")
    print(f"Output path: {config['output']['path']}")
    
    reconstruction = Reconstruction3D(config)
    
    # Run reconstruction
    success = reconstruction.run_reconstruction()
    
    if not success:
        print("Reconstruction failed!")
        return 1
    
    # Show statistics if requested
    if args.stats:
        stats = reconstruction.get_reconstruction_stats()
        print("\nReconstruction Statistics:")
        print(f"Number of cameras: {stats.get('num_cameras', 0)}")
        print(f"Number of 3D points: {stats.get('num_points', 0)}")
        if 'bbox_size' in stats:
            size = stats['bbox_size']
            print(f"Bounding box size: [{size[0]:.3f}, {size[1]:.3f}, {size[2]:.3f}]")
        if 'num_vertices' in stats:
            print(f"Mesh vertices: {stats['num_vertices']}")
            print(f"Mesh triangles: {stats['num_triangles']}")
    
    # Show visualization if requested
    if args.visualize:
        reconstruction.visualize_results()
    
    print("\nReconstruction completed successfully!")
    print(f"Results saved to: {config['output']['path']}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())