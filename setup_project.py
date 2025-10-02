#!/usr/bin/env python3
"""
Setup script to initialize the 3D reconstruction project with example data.
"""

import os
import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.camera import CameraManager
from src.segmentation import SegmentationProcessor


def create_directory_structure():
    """Create the required directory structure."""
    directories = [
        'data/images',
        'data/camera_params',
        'output',
        'examples',
        'tests'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")


def create_example_data():
    """Create example camera parameters and segmentation images."""
    print("Creating example camera parameters...")
    camera_manager = CameraManager('data/camera_params')
    camera_manager.create_example_camera_files()
    
    print("Creating example segmentation images...")
    segmentation_processor = SegmentationProcessor('data/images')
    segmentation_processor.create_example_segmentation_images()


def create_readme_documentation():
    """Create comprehensive README documentation."""
    readme_content = """# 3D Reconstruction from Semantic Segmentation

This project implements a 3D reconstruction pipeline that processes semantic segmentation images from multiple camera viewpoints to create 3D point clouds and meshes.

## Features

- **Multi-view reconstruction**: Process images from multiple camera angles
- **Semantic segmentation support**: Work with color-coded or class-indexed segmentation images
- **Camera parameter handling**: Support for camera intrinsics and extrinsic poses
- **Feature-based matching**: ORB, SIFT, or SURF feature detection and matching
- **3D point cloud generation**: Triangulation-based 3D point reconstruction
- **Mesh generation**: Poisson surface reconstruction for creating 3D meshes
- **Flexible configuration**: YAML-based configuration system
- **Visualization**: Built-in visualization using Open3D

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Set up the project structure and example data:
```bash
python setup_project.py
```

## Usage

### Quick Start with Example Data

1. Create example data:
```bash
python run_reconstruction.py --create-examples
```

2. Run reconstruction with visualization:
```bash
python run_reconstruction.py --visualize --stats
```

### Using Your Own Data

1. **Prepare your data structure:**
```
data/
├── images/
│   ├── camera_00_segmentation.png
│   ├── camera_01_segmentation.png
│   └── ...
└── camera_params/
    ├── camera_00_intrinsics.json
    ├── camera_00_pose.json
    ├── camera_01_intrinsics.json
    ├── camera_01_pose.json
    └── ...
```

2. **Camera intrinsics format** (`camera_XX_intrinsics.json`):
```json
{
  "fx": 800.0,
  "fy": 800.0,
  "cx": 320.0,
  "cy": 240.0,
  "width": 640,
  "height": 480,
  "distortion": [0.0, 0.0, 0.0, 0.0, 0.0]
}
```

3. **Camera pose format** (`camera_XX_pose.json`):
```json
{
  "rotation": [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0]
  ],
  "translation": [0.0, 0.0, 0.0]
}
```

4. **Run reconstruction:**
```bash
python run_reconstruction.py --images data/images --camera-params data/camera_params --output output
```

### Configuration

Modify `config.yaml` to customize reconstruction parameters:

- **Feature detection**: Choose between ORB, SIFT, SURF
- **Matching parameters**: Adjust ratio thresholds and matching methods
- **Point cloud processing**: Configure outlier removal and downsampling
- **Mesh generation**: Set Poisson reconstruction parameters
- **Output formats**: Choose between PLY, PCD, OBJ formats

### Command Line Options

```bash
python run_reconstruction.py [OPTIONS]

Options:
  --config CONFIG           Path to configuration file (default: config.yaml)
  --images IMAGES          Path to segmentation images directory
  --camera-params PARAMS   Path to camera parameters directory  
  --output OUTPUT          Output directory
  --create-examples        Create example data files
  --visualize             Show visualization after reconstruction
  --stats                 Print reconstruction statistics
```

## Output Files

The reconstruction generates several output files:

- **Point cloud**: `output/reconstruction.ply` - 3D point cloud
- **Mesh**: `output/reconstruction_mesh.obj` - 3D mesh (if enabled)
- **Camera poses**: `output/estimated_poses.json` - Estimated camera poses
- **Statistics**: Console output with reconstruction metrics

## Segmentation Image Requirements

- **Format**: PNG, JPG, JPEG, TIFF, BMP
- **Naming**: `camera_XX_segmentation.ext` where XX is camera ID
- **Content**: Either:
  - Color-coded segmentation (different colors for different classes)
  - Grayscale with class indices
  - Binary masks (foreground/background)

## Technical Details

The reconstruction pipeline follows these steps:

1. **Input validation**: Check camera parameters and segmentation images
2. **Feature extraction**: Detect features within segmented regions
3. **Feature matching**: Match features between camera pairs
4. **Pose estimation**: Estimate camera poses (if not provided)
5. **Triangulation**: Compute 3D points from matched features
6. **Point cloud processing**: Filter outliers and downsample
7. **Mesh generation**: Create surface mesh using Poisson reconstruction

## Troubleshooting

- **No features detected**: Check segmentation image quality and feature detector settings
- **Poor matching**: Adjust matcher ratio threshold or try different feature detectors
- **Sparse reconstruction**: Ensure sufficient overlap between camera views
- **Mesh artifacts**: Tune Poisson reconstruction depth parameter

## Dependencies

- OpenCV: Computer vision and feature processing
- Open3D: 3D point cloud and mesh processing
- NumPy: Numerical computations
- SciPy: Scientific computing
- Matplotlib: Visualization
- PyYAML: Configuration file parsing

## License

This project is open source. Please refer to the LICENSE file for details.
"""
    
    with open('README.md', 'w') as f:
        f.write(readme_content)
    
    print("Created comprehensive README.md")


def main():
    parser = argparse.ArgumentParser(description='Setup 3D reconstruction project')
    parser.add_argument('--skip-examples', action='store_true',
                       help='Skip creating example data')
    parser.add_argument('--skip-docs', action='store_true',
                       help='Skip creating documentation')
    
    args = parser.parse_args()
    
    print("Setting up 3D reconstruction project...")
    
    # Create directory structure
    create_directory_structure()
    
    # Create example data unless skipped
    if not args.skip_examples:
        create_example_data()
    
    # Create documentation unless skipped
    if not args.skip_docs:
        create_readme_documentation()
    
    print("\nProject setup completed!")
    print("\nNext steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    if not args.skip_examples:
        print("2. Run example reconstruction: python run_reconstruction.py --visualize --stats")
    print("3. Replace example data with your own segmentation images and camera parameters")
    print("4. Customize config.yaml for your specific needs")


if __name__ == '__main__':
    main()