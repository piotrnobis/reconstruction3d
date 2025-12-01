# 3D Reconstruction Pipeline

A camera-based 3D reconstruction system for the STAIN 2 multi-camera setup that combines semantic segmentation, feature matching, and stereo triangulation.

## Purpose

Reconstructs 3D point clouds from multiple calibrated camera views with semantic class labeling. The pipeline processes cropped images through segmentation, matches features across camera pairs, triangulates 3D points, and generates interactive visualizations with per-class analysis.

## Pipeline Steps

1. **Load camera parameters** - Read HALCON calibration (intrinsics, distortion, 6DOF poses)
2. **Load and crop images** - Apply ROI boundaries from `roi_all.json`
3. **Semantic segmentation** - DeepLabV3 inference (3 classes: black/gray85/gray170)
4. **Feature extraction and matching** - Extract and match features between camera pairs:
   - **SIFT + FLANN** (`visualize_cameras_demo.py`): Handcrafted features with Lowe's ratio test
   - **LightGlueStick** (`visualize_cameras_lightgluestick.py`): Neural keypoints (SuperPoint) + line segments (LSD) with adaptive matching
5. **Stereo triangulation** - Reconstruct 3D points from matched features
6. **Semantic class assignment** - Map 2D segmentation labels to 3D points
7. **Point cloud filtering** - Remove outliers and unwanted classes
8. **3D visualization** - Interactive Plotly with cameras, frustums, and colored point cloud

## Feature Matching Methods

### SIFT + FLANN (`visualize_cameras_demo.py`)
- SIFT keypoint detection (configurable contrast/edge thresholds)
- FLANN matcher with Lowe's ratio test (default 0.85)
- Reprojection error filtering (default 2.0 pixels)
- Statistical outlier removal per semantic class

### LightGlueStick (`visualize_cameras_lightgluestick.py`)
- SuperPoint keypoint detector (max 2048 keypoints, learned descriptors)
- LSD line segment detector (max 250 lines, min_length=15px)
- LightGlue adaptive matcher (0.95 confidence threshold for points and lines)
- ROI margin shrinkage (default 50px per side)
- Coordinate transformation from ROI to full-image space (5496×3672)
- Saves features per camera: keypoints, line segments
- Saves matches per pair: point match indices/coordinates, line match indices/coordinates
- Visualizes matches: color-coded point matches, HSV-colored line matches, ROI boundaries
- Triangulation: currently uses only point matches (line matches saved but not triangulated)
- Reprojection error filtering (default 2.0 pixels, recommended 5.0+ for better results)
- Statistical outlier removal per semantic class

## Usage

### SIFT + FLANN Method

#### Basic Run
```bash
python visualize_cameras_demo.py \
  --cameras 2,4,5,7,10 \
  --image-id <run-identifier> \
  --export output.html
```

#### Full Pipeline with Options
```bash
python visualize_cameras_demo.py \
  --cameras 2,4,5,7,10 \
  --remove-classes 0 \
  --show-class-bboxes \
  --save-class-heights class_max_dists.json \
  --export output.html \
  --image-id afb24214-d6a0-4f64-9304-c0b0c542b158
```

#### Key Arguments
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

### LightGlueStick Method

#### Basic Run
```bash
python visualize_cameras_lightgluestick.py \
  --cameras 2,4,5,7,10 \
  --image-id <run-identifier> \
  --export output.html
```

#### Full Pipeline with Options
```bash
python visualize_cameras_lightgluestick.py \
  --cameras 2,4,5,7,10 \
  --remove-classes 0 \
  --show-class-bboxes \
  --save-class-heights class_max_dists.json \
  --export output.html \
  --image-id afb24214-d6a0-4f64-9304-c0b0c542b158 \
  --lightglue-roi-margin 50 \
  --reproj-threshold 5.0
```

#### Key Arguments
- `--image-id`: Required. Run identifier for input/output folder structure
- `--cameras`: Camera IDs to process (default: all 15 cameras)
- `--remove-classes`: Comma-separated class indices to exclude (default: 0)
- `--show-class-bboxes`: Display oriented bounding boxes per semantic class
- `--save-class-heights`: Export per-class height statistics to JSON
- `--export`: Save visualization (`.html` for interactive, `.png` for static)
- `--lightglue-roi-margin`: Margin to shrink ROI by (default: 50 pixels per side)
- `--reproj-threshold`: Max reprojection error in pixels (default: 2.0, recommended: 5.0+ for LightGlue)
- `--outlier-nb-neighbors`: Neighbors for outlier removal (default: 10)
- `--outlier-std-ratio`: Std deviation threshold for outlier removal (default: 0.5)
- `--no-outlier-filter`: Disable statistical outlier removal

## Directory Structure

### SIFT + FLANN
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

### LightGlueStick
```
project/runs/<image-id>/
├── images_cropped/          # Input: cropped RGB images
├── segs_cropped/            # Generated: raw segmentation outputs (512×512)
├── segs_cropped_reshaped/   # Generated: segmentation resized to RGB size
├── images/                  # Generated: reconstructed full-size RGB
├── segs/                    # Generated: reconstructed full-size segmentation
├── roi_all.json             # Required: ROI offsets for reconstruction
├── lightglue_features/      # Generated: LightGlueStick features and matches
│   ├── features/            # Per-camera keypoints and line segments
│   ├── matches/             # Per-pair point/line match indices and coordinates
│   └── overlay_matches/     # Visualization of matches with ROI boundaries
├── triangulated_points/     # Generated: 3D points (.npz, .ply)
└── visualizations/          # Generated: HTML/PNG outputs
```

## Requirements

### SIFT + FLANN
- Python 3.8+
- OpenCV (cv2) with SIFT support
- NumPy
- Plotly
- Open3D
- PyTorch (for segmentation inference)

### LightGlueStick
- Python 3.8+
- OpenCV (cv2)
- NumPy
- Plotly
- Open3D
- PyTorch (for segmentation inference and LightGlue/SuperPoint)
- LightGlueStick v1.0 (joint point and line matching)

## Output

- PLY point cloud: `sparse_points_clean.ply` (semantic colors)
- Interactive visualization: HTML with cameras, frustums, 3D points
- Height statistics: JSON with per-class max distances to reference plane
- Feature visualizations: Match overlays with ROI boundaries (LightGlueStick) or keypoint debug images (SIFT)
