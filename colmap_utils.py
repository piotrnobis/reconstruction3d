"""
colmap_utils.py

Utility functions for COLMAP pipeline integration.
Contains: write_colmap_cameras, write_colmap_images
"""
from pathlib import Path

def write_colmap_cameras(cameras, output_path):
    """Write COLMAP-format cameras.txt from cameras dict."""
    with open(output_path, 'w') as f:
        for cam_id, cam in cameras.items():
            p = cam.parameters
            fx = p.focus / p.sx
            fy = p.focus / p.sy
            cx = p.cx
            cy = p.cy
            width = int(p.image_width)
            height = int(p.image_height)
            # Set distortion coefficients to zero (images are undistorted)
            line = f"{cam_id} OPENCV {width} {height} {fx} {fy} {cx} {cy} 0 0 0 0\n"
            f.write(line)

def write_colmap_images(cameras, output_path, image_dir):
    """Write COLMAP-format images.txt from cameras dict."""
    with open(output_path, 'w') as f:
        for cam_id, cam in cameras.items():
            image_name = f"camera_{cam_id}_rgb.jpeg"
            image_path = Path(image_dir) / image_name
            # Example: IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
            # Dummy values for pose (to be filled by COLMAP or pose priors)
            line = f"{cam_id} 1 0 0 0 0 0 0 {cam_id} {image_name}\n"
            f.write(line)
