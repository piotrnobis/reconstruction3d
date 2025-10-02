"""
Camera handling for 3D reconstruction from semantic segmentation images.
"""

import numpy as np
import json
import os
from typing import Dict, List, Tuple, Optional


class CameraIntrinsics:
    """Handles camera intrinsic parameters."""
    
    def __init__(self, fx: float, fy: float, cx: float, cy: float, 
                 width: int, height: int, distortion: Optional[np.ndarray] = None):
        """
        Initialize camera intrinsics.
        
        Args:
            fx, fy: Focal lengths in pixels
            cx, cy: Principal point coordinates
            width, height: Image dimensions
            distortion: Distortion coefficients [k1, k2, p1, p2, k3]
        """
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height
        self.distortion = distortion if distortion is not None else np.zeros(5)
        
        # Create camera matrix
        self.K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float32)
    
    @classmethod
    def from_json(cls, json_path: str) -> 'CameraIntrinsics':
        """Load camera intrinsics from JSON file."""
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        return cls(
            fx=data['fx'],
            fy=data['fy'],
            cx=data['cx'],
            cy=data['cy'],
            width=data['width'],
            height=data['height'],
            distortion=np.array(data.get('distortion', [0, 0, 0, 0, 0]))
        )
    
    def to_json(self, json_path: str):
        """Save camera intrinsics to JSON file."""
        data = {
            'fx': self.fx,
            'fy': self.fy,
            'cx': self.cx,
            'cy': self.cy,
            'width': self.width,
            'height': self.height,
            'distortion': self.distortion.tolist()
        }
        
        with open(json_path, 'w') as f:
            json.dump(data, f, indent=2)


class CameraPose:
    """Handles camera pose (position and orientation)."""
    
    def __init__(self, rotation: np.ndarray, translation: np.ndarray):
        """
        Initialize camera pose.
        
        Args:
            rotation: 3x3 rotation matrix
            translation: 3x1 translation vector
        """
        self.R = rotation.astype(np.float32)
        self.t = translation.reshape(3, 1).astype(np.float32)
        
        # Create 4x4 transformation matrix
        self.T = np.eye(4, dtype=np.float32)
        self.T[:3, :3] = self.R
        self.T[:3, 3] = self.t.flatten()
    
    @classmethod
    def from_json(cls, json_path: str) -> 'CameraPose':
        """Load camera pose from JSON file."""
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        rotation = np.array(data['rotation'])
        translation = np.array(data['translation'])
        
        return cls(rotation, translation)
    
    def to_json(self, json_path: str):
        """Save camera pose to JSON file."""
        data = {
            'rotation': self.R.tolist(),
            'translation': self.t.flatten().tolist()
        }
        
        with open(json_path, 'w') as f:
            json.dump(data, f, indent=2)


class CameraManager:
    """Manages multiple cameras and their parameters."""
    
    def __init__(self, camera_params_path: str):
        """
        Initialize camera manager.
        
        Args:
            camera_params_path: Path to directory containing camera parameter files
        """
        self.camera_params_path = camera_params_path
        self.intrinsics = {}
        self.poses = {}
        self.image_files = {}
        
        self.load_all_cameras()
    
    def load_all_cameras(self):
        """Load all camera parameters from the camera params directory."""
        if not os.path.exists(self.camera_params_path):
            print(f"Warning: Camera params path {self.camera_params_path} does not exist")
            return
        
        # Look for camera parameter files
        for filename in os.listdir(self.camera_params_path):
            if filename.endswith('_intrinsics.json'):
                camera_id = filename.replace('_intrinsics.json', '')
                intrinsics_path = os.path.join(self.camera_params_path, filename)
                
                # Load intrinsics
                self.intrinsics[camera_id] = CameraIntrinsics.from_json(intrinsics_path)
                
                # Look for corresponding pose file
                pose_path = os.path.join(self.camera_params_path, f"{camera_id}_pose.json")
                if os.path.exists(pose_path):
                    self.poses[camera_id] = CameraPose.from_json(pose_path)
    
    def get_camera_ids(self) -> List[str]:
        """Get list of available camera IDs."""
        return list(self.intrinsics.keys())
    
    def get_intrinsics(self, camera_id: str) -> Optional[CameraIntrinsics]:
        """Get camera intrinsics for a specific camera."""
        return self.intrinsics.get(camera_id)
    
    def get_pose(self, camera_id: str) -> Optional[CameraPose]:
        """Get camera pose for a specific camera."""
        return self.poses.get(camera_id)
    
    def create_example_camera_files(self):
        """Create example camera parameter files."""
        os.makedirs(self.camera_params_path, exist_ok=True)
        
        # Example intrinsics
        example_intrinsics = CameraIntrinsics(
            fx=800.0, fy=800.0, cx=320.0, cy=240.0,
            width=640, height=480
        )
        
        # Example poses (cameras positioned around origin)
        angles = [0, 45, 90, 135, 180, 225, 270, 315]
        radius = 2.0
        
        for i, angle in enumerate(angles):
            camera_id = f"camera_{i:02d}"
            
            # Save intrinsics
            intrinsics_path = os.path.join(self.camera_params_path, f"{camera_id}_intrinsics.json")
            example_intrinsics.to_json(intrinsics_path)
            
            # Create pose (camera looking at origin)
            angle_rad = np.radians(angle)
            x = radius * np.cos(angle_rad)
            z = radius * np.sin(angle_rad)
            y = 0.5
            
            # Camera position
            translation = np.array([x, y, z])
            
            # Camera looking at origin
            forward = -translation / np.linalg.norm(translation)
            up = np.array([0, 1, 0])
            right = np.cross(forward, up)
            up = np.cross(right, forward)
            
            # Normalize
            right = right / np.linalg.norm(right)
            up = up / np.linalg.norm(up)
            
            # Create rotation matrix
            rotation = np.column_stack([right, up, -forward])
            
            pose = CameraPose(rotation, translation)
            pose_path = os.path.join(self.camera_params_path, f"{camera_id}_pose.json")
            pose.to_json(pose_path)