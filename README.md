# 3D Reconstruction from Semantic Segmentation

This project implements a complete 3D reconstruction pipeline that processes semantic segmentation images from multiple camera viewpoints to create 3D point clouds and meshes.

## Features

- **Multi-view reconstruction**: Process images from multiple camera angles
- **Semantic segmentation support**: Work with color-coded or class-indexed segmentation images
- **Camera parameter handling**: Support for camera intrinsics and extrinsic poses
- **Feature-based matching**: ORB, SIFT, or SURF feature detection and matching
- **3D point cloud generation**: Triangulation-based 3D point reconstruction
- **Mesh generation**: Poisson surface reconstruction for creating 3D meshes
- **Flexible configuration**: YAML-based configuration system
- **Visualization**: Built-in visualization using Open3D

## Quick Start

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Create example data and run reconstruction:**
```bash
python run_reconstruction.py --create-examples
python run_reconstruction.py --stats
```

3. **View results:** The reconstruction will generate:
   - `output/reconstruction.ply` - 3D point cloud
   - `output/reconstruction_mesh.obj` - 3D mesh
   - `output/estimated_poses.json` - Camera poses

## Project Structure

```
reconstruction3d/
├── src/                    # Core modules
│   ├── camera.py          # Camera parameter handling
│   ├── segmentation.py    # Segmentation image processing
│   └── reconstruction.py  # Main 3D reconstruction pipeline
├── data/                  # Input data
│   ├── images/           # Segmentation images
│   └── camera_params/    # Camera intrinsics and poses
├── output/               # Reconstruction results
├── examples/             # Example usage scripts
├── config.yaml          # Configuration file
├── run_reconstruction.py # Main executable script
└── setup_project.py     # Project setup script
```

## Using Your Own Data

### 1. Prepare Data Structure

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

### 2. Camera Intrinsics Format

Create `camera_XX_intrinsics.json` files:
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

### 3. Camera Pose Format

Create `camera_XX_pose.json` files:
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

### 4. Segmentation Images

- **Format**: PNG, JPG, JPEG, TIFF, BMP
- **Naming**: `camera_XX_segmentation.ext` where XX is camera ID
- **Content**: Color-coded segmentation or binary masks

## Configuration

Modify `config.yaml` to customize reconstruction parameters:

```yaml
# Feature detection
reconstruction:
  feature_detector: "ORB"    # ORB, SIFT, SURF
  max_features: 5000
  matcher_type: "BF"         # BF (BruteForce), FLANN
  match_ratio_threshold: 0.7
  
  # Point cloud processing
  statistical_outlier_removal: true
  voxel_downsampling: true
  voxel_size: 0.01
  
  # Mesh generation
  generate_mesh: true
  poisson_depth: 9
```

## Command Line Usage

```bash
# Basic reconstruction
python run_reconstruction.py

# With custom paths
python run_reconstruction.py --images data/images --camera-params data/camera_params --output results

# Create example data
python run_reconstruction.py --create-examples

# Run with statistics and visualization
python run_reconstruction.py --stats --visualize

# Custom configuration
python run_reconstruction.py --config my_config.yaml
```

## Pipeline Overview

The reconstruction follows these steps:

1. **Input Validation**: Check camera parameters and segmentation images
2. **Feature Extraction**: Detect features within segmented regions using ORB/SIFT/SURF
3. **Feature Matching**: Match features between camera pairs
4. **Pose Estimation**: Estimate camera poses (if not provided)
5. **Triangulation**: Compute 3D points from matched features
6. **Point Cloud Processing**: Filter outliers and downsample
7. **Mesh Generation**: Create surface mesh using Poisson reconstruction
8. **Output**: Save point cloud, mesh, and camera poses

## Example Results

After running the reconstruction, you'll get:

- **Point Cloud**: Sparse 3D points from feature triangulation
- **Mesh**: Surface reconstruction showing the 3D structure
- **Statistics**: Number of points, cameras, bounding box size
- **Camera Poses**: Estimated or provided camera positions

## Dependencies

- **OpenCV**: Computer vision and feature processing
- **Open3D**: 3D point cloud and mesh processing
- **NumPy**: Numerical computations
- **SciPy**: Scientific computing
- **Matplotlib**: Visualization
- **PyYAML**: Configuration file parsing

## Troubleshooting

- **No features detected**: Check segmentation image quality and adjust feature detector settings
- **Poor matching**: Try different feature detectors or adjust matching thresholds
- **Sparse reconstruction**: Ensure sufficient overlap between camera views
- **Memory issues**: Reduce max_features or use voxel downsampling

## Advanced Usage

See `examples/example_usage.py` for programmatic usage examples and custom camera setup.

## Contributing

This project provides a foundation for 3D reconstruction from semantic segmentation. Contributions are welcome for:

- Improved feature matching algorithms
- Better depth estimation methods
- Enhanced mesh generation techniques
- Support for additional file formats

## License

Open source project. See LICENSE file for details.