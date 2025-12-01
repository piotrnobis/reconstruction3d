# 3D Reconstruction Pipeline

A camera-based 3D reconstruction system for the STAIN 2 multi-camera setup that combines semantic segmentation, SIFT feature matching, and stereo triangulation.

## Purpose

Reconstructs 3D point clouds from multiple calibrated camera views with semantic class labeling. The pipeline processes cropped images through segmentation, matches features across camera pairs, triangulates 3D points, and generates interactive visualizations with per-class analysis.

## Key Methods

### Computer Vision
- **SIFT Feature Detection**: Extracts and matches keypoints between camera pairs with configurable contrast/edge thresholds
- **FLANN Matching**: Efficient feature matching with Lowe's ratio test for robust correspondences
- **Stereo Triangulation**: Reconstructs 3D points from matched 2D features using calibrated camera parameters
- **Statistical Outlier Removal**: Per-class noise filtering using Open3D's neighborhood-based approach

### Semantic Processing
- **DeepLabV3 Segmentation**: Inference on cropped images with automatic resizing to match RGB dimensions
- **Semantic Coloring**: Assigns class labels (0=black, 1=gray85, 2=gray170) to reconstructed 3D points
- **Class Filtering**: Removes specified semantic classes from reconstruction

### Geometric Operations
- **ROI-Based Reconstruction**: Reconstructs full-size (5496×3672) images from cropped regions using offset metadata
- **HALCON Pose Conversion**: Transforms camera poses (6DOF: translation + Rx→Ry→Rz rotation) to 4×4 matrices
- **Reprojection Error Filtering**: Validates 3D points by checking back-projection consistency

### Visualization
- **3D Interactive Plotly**: Camera positions, frustums, reference plane, colored point cloud
- **Oriented Bounding Boxes**: Per-class 3D boxes aligned with reference plane normal
- **Distance Analysis**: Computes max perpendicular distance per class to reference plane

## Usage

### Basic Run
```bash
python visualize_cameras_demo.py \
  --cameras 2,4,5,7,10 \
  --image-id <run-identifier> \
  --export output.html
```

### Full Pipeline with Options
```bash
python visualize_cameras_demo.py \
  --cameras 2,4,5,7,10 \
  --remove-classes 0 \
  --show-class-bboxes \
  --save-class-heights class_max_dists.json \
  --export output.html \
  --image-id afb24214-d6a0-4f64-9304-c0b0c542b158
```

### Key Arguments
- `--image-id`: Required. Run identifier for input/output folder structure
- `--cameras`: Camera IDs to process (default: all 15 cameras)
- `--remove-classes`: Comma-separated class indices to exclude (default: 0)
- `--show-class-bboxes`: Display oriented bounding boxes per semantic class
- `--save-class-heights`: Export per-class height statistics to JSON
- `--export`: Save visualization (`.html` for interactive, `.png` for static)
- `--sift-contrast`: SIFT contrast threshold (default: 0.01, lower = more keypoints)
- `--ratio-threshold`: Lowe's ratio test threshold (default: 0.85)
- `--reproj-threshold`: Max reprojection error in pixels (default: 2.0)
- `--outlier-nb-neighbors`: Neighbors for outlier removal (default: 10)
- `--outlier-std-ratio`: Std deviation threshold for outlier removal (default: 0.5)

## Directory Structure

```
project/runs/<image-id>/
├── images_cropped/          # Input: cropped RGB images
├── segs_cropped/            # Generated: raw segmentation outputs (512×512)
├── segs_cropped_reshaped/   # Generated: segmentation resized to RGB size
├── images/                  # Generated: reconstructed full-size RGB
├── segs/                    # Generated: reconstructed full-size segmentation
├── roi_all.json             # Required: ROI offsets for reconstruction
├── sift_features/           # Generated: SIFT keypoints and matches
├── triangulated_points/     # Generated: 3D points (.npz, .ply)
└── visualizations/          # Generated: HTML/PNG outputs
```

## Requirements

- Python 3.8+
- OpenCV (cv2) with SIFT support
- NumPy
- Plotly
- Open3D
- PyTorch (for segmentation inference)

## Output

- **PLY Point Cloud**: `sparse_points_clean.ply` (with semantic colors)
- **Interactive Visualization**: HTML with camera poses, frustums, and 3D points
- **Height Statistics**: JSON with per-class max distances to reference plane
- **Debug Overlays**: SIFT keypoints and match visualizations
