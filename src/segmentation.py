"""
Semantic segmentation processing for 3D reconstruction.
"""

import cv2
import numpy as np
import os
from typing import Dict, List, Tuple, Optional
from PIL import Image


class SegmentationProcessor:
    """Processes semantic segmentation images for 3D reconstruction."""
    
    def __init__(self, images_path: str):
        """
        Initialize segmentation processor.
        
        Args:
            images_path: Path to directory containing segmentation images
        """
        self.images_path = images_path
        self.segmentation_images = {}
        self.class_colors = {}
        self.load_images()
    
    def load_images(self):
        """Load all segmentation images from the images directory."""
        if not os.path.exists(self.images_path):
            print(f"Warning: Images path {self.images_path} does not exist")
            return
        
        # Load all image files
        image_extensions = {'.png', '.jpg', '.jpeg', '.tiff', '.bmp'}
        
        for filename in os.listdir(self.images_path):
            if any(filename.lower().endswith(ext) for ext in image_extensions):
                image_path = os.path.join(self.images_path, filename)
                
                # Extract camera ID from filename (e.g., "camera_00_segmentation.png" -> "camera_00")
                camera_id = self._extract_camera_id(filename)
                
                # Load image
                image = cv2.imread(image_path, cv2.IMREAD_COLOR)
                if image is not None:
                    self.segmentation_images[camera_id] = image
                    self._analyze_segmentation_classes(image)
    
    def _extract_camera_id(self, filename: str) -> str:
        """Extract camera ID from image filename."""
        # Remove extension
        name = os.path.splitext(filename)[0]
        
        # Look for camera_XX pattern
        if 'camera_' in name:
            parts = name.split('_')
            for i, part in enumerate(parts):
                if part == 'camera' and i + 1 < len(parts):
                    return f"camera_{parts[i + 1]}"
        
        # Fallback: use filename without extension
        return name
    
    def _analyze_segmentation_classes(self, image: np.ndarray):
        """Analyze unique colors/classes in segmentation image."""
        # Get unique colors
        reshaped = image.reshape(-1, 3)
        unique_colors = np.unique(reshaped, axis=0)
        
        # Store unique colors as potential class colors
        for color in unique_colors:
            color_key = tuple(color)
            if color_key not in self.class_colors:
                self.class_colors[color_key] = len(self.class_colors)
    
    def get_segmentation_mask(self, camera_id: str, class_id: int = None, 
                            color: Tuple[int, int, int] = None) -> Optional[np.ndarray]:
        """
        Get binary mask for specific class or color.
        
        Args:
            camera_id: Camera identifier
            class_id: Class ID (if using indexed classes)
            color: RGB color tuple (if using color-based segmentation)
            
        Returns:
            Binary mask or None if image not found
        """
        if camera_id not in self.segmentation_images:
            return None
        
        image = self.segmentation_images[camera_id]
        
        if color is not None:
            # Create mask for specific color
            mask = np.all(image == color, axis=2).astype(np.uint8) * 255
        elif class_id is not None:
            # For indexed segmentation (grayscale with class IDs)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            mask = (gray == class_id).astype(np.uint8) * 255
        else:
            # Return non-black pixels as foreground
            mask = np.any(image > 0, axis=2).astype(np.uint8) * 255
        
        return mask
    
    def extract_features_from_mask(self, camera_id: str, mask: np.ndarray, 
                                 feature_detector: str = 'ORB', 
                                 max_features: int = 5000) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        """
        Extract features from masked regions.
        
        Args:
            camera_id: Camera identifier
            mask: Binary mask
            feature_detector: Type of feature detector ('ORB', 'SIFT', 'SURF')
            max_features: Maximum number of features to extract
            
        Returns:
            Tuple of (keypoints, descriptors)
        """
        if camera_id not in self.segmentation_images:
            return [], np.array([])
        
        image = self.segmentation_images[camera_id]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Create feature detector
        if feature_detector == 'ORB':
            detector = cv2.ORB_create(nfeatures=max_features)
        elif feature_detector == 'SIFT':
            detector = cv2.SIFT_create(nfeatures=max_features)
        elif feature_detector == 'SURF':
            detector = cv2.xfeatures2d.SURF_create()
        else:
            raise ValueError(f"Unsupported feature detector: {feature_detector}")
        
        # Detect and compute features within mask
        keypoints, descriptors = detector.detectAndCompute(gray, mask)
        
        if descriptors is None:
            descriptors = np.array([])
        
        return keypoints, descriptors
    
    def get_3d_points_from_segmentation(self, camera_id: str, camera_intrinsics, 
                                      depth_estimation_method: str = 'stereo') -> np.ndarray:
        """
        Estimate 3D points from segmentation using various methods.
        
        Args:
            camera_id: Camera identifier
            camera_intrinsics: Camera intrinsic parameters
            depth_estimation_method: Method for depth estimation
            
        Returns:
            Array of 3D points
        """
        if camera_id not in self.segmentation_images:
            return np.array([])
        
        # This is a placeholder for depth estimation
        # In practice, you would implement:
        # 1. Stereo matching between multiple views
        # 2. Structure from Motion (SfM)
        # 3. Multi-view stereo (MVS)
        # 4. Neural depth estimation
        
        image = self.segmentation_images[camera_id]
        height, width = image.shape[:2]
        
        # Placeholder: create some example 3D points
        # In real implementation, this would come from depth estimation
        points_3d = []
        
        # Sample points from segmentation regions
        for y in range(0, height, 10):
            for x in range(0, width, 10):
                if np.any(image[y, x] > 0):  # Non-black pixel
                    # Project 2D point to 3D (assuming depth = 1.0 as placeholder)
                    depth = 1.0  # This would come from actual depth estimation
                    
                    # Unproject pixel to 3D
                    x_3d = (x - camera_intrinsics.cx) * depth / camera_intrinsics.fx
                    y_3d = (y - camera_intrinsics.cy) * depth / camera_intrinsics.fy
                    z_3d = depth
                    
                    points_3d.append([x_3d, y_3d, z_3d])
        
        return np.array(points_3d)
    
    def visualize_segmentation(self, camera_id: str, save_path: str = None):
        """
        Visualize segmentation image with class colors.
        
        Args:
            camera_id: Camera identifier
            save_path: Optional path to save visualization
        """
        if camera_id not in self.segmentation_images:
            print(f"No segmentation image found for camera {camera_id}")
            return
        
        image = self.segmentation_images[camera_id]
        
        # Create visualization
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(12, 8))
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title(f'Segmentation Image - {camera_id}')
        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
        else:
            plt.show()
        
        plt.close()
    
    def get_available_cameras(self) -> List[str]:
        """Get list of cameras with loaded segmentation images."""
        return list(self.segmentation_images.keys())
    
    def get_class_colors(self) -> Dict[Tuple[int, int, int], int]:
        """Get mapping of colors to class IDs."""
        return self.class_colors.copy()
    
    def create_example_segmentation_images(self):
        """Create example segmentation images for testing."""
        os.makedirs(self.images_path, exist_ok=True)
        
        # Create more realistic example segmentation images with overlapping features
        width, height = 640, 480
        
        # Define some class colors
        colors = [
            (0, 0, 0),      # Background (black)
            (255, 0, 0),    # Class 1 (red)
            (0, 255, 0),    # Class 2 (green)
            (0, 0, 255),    # Class 3 (blue)
            (255, 255, 0),  # Class 4 (yellow)
            (255, 0, 255),  # Class 5 (magenta)
            (0, 255, 255),  # Class 6 (cyan)
        ]
        
        # Create a shared 3D scene that all cameras can see
        # This simulates a real scenario with consistent objects visible from multiple angles
        
        for i in range(8):  # Create 8 example images
            camera_id = f"camera_{i:02d}"
            filename = f"{camera_id}_segmentation.png"
            filepath = os.path.join(self.images_path, filename)
            
            # Create segmentation pattern
            image = np.zeros((height, width, 3), dtype=np.uint8)
            
            # Camera angle simulation
            angle = i * (2 * np.pi / 8)  # 8 cameras around a circle
            
            # Create consistent objects that appear in multiple views with perspective changes
            center_x, center_y = width // 2, height // 2
            
            # Central object (always visible)
            central_radius = max(30, 60 - i * 3)  # Varies with viewing angle
            cv2.circle(image, (center_x, center_y), central_radius, colors[1], -1)
            
            # Add texture/features within the central object
            for k in range(5):
                inner_x = center_x + int(15 * np.cos(k * np.pi / 3 + angle))
                inner_y = center_y + int(15 * np.sin(k * np.pi / 3 + angle))
                cv2.circle(image, (inner_x, inner_y), 5, colors[2], -1)
            
            # Side objects that appear in adjacent views
            if i < 7:  # Object visible from cameras 0-6
                side_x = center_x + int(120 * np.cos(angle))
                side_y = center_y + int(80 * np.sin(angle))
                if 0 <= side_x < width and 0 <= side_y < height:
                    cv2.rectangle(image, 
                                (max(0, side_x - 40), max(0, side_y - 30)), 
                                (min(width, side_x + 40), min(height, side_y + 30)), 
                                colors[3], -1)
            
            if i > 0:  # Object visible from cameras 1-7
                side_x = center_x - int(120 * np.cos(angle))
                side_y = center_y - int(80 * np.sin(angle))
                if 0 <= side_x < width and 0 <= side_y < height:
                    cv2.rectangle(image, 
                                (max(0, side_x - 30), max(0, side_y - 40)), 
                                (min(width, side_x + 30), min(height, side_y + 40)), 
                                colors[4], -1)
            
            # Add some random features that help with matching
            np.random.seed(42 + i)  # Consistent but varied patterns
            for _ in range(10):
                rand_x = np.random.randint(50, width - 50)
                rand_y = np.random.randint(50, height - 50)
                rand_size = np.random.randint(5, 15)
                color_idx = np.random.randint(1, len(colors))
                cv2.circle(image, (rand_x, rand_y), rand_size, colors[color_idx], -1)
            
            # Add some line features
            for j in range(3):
                pt1_x = center_x + int(100 * np.cos(angle + j * np.pi / 4))
                pt1_y = center_y + int(100 * np.sin(angle + j * np.pi / 4))
                pt2_x = center_x + int(150 * np.cos(angle + j * np.pi / 4))
                pt2_y = center_y + int(150 * np.sin(angle + j * np.pi / 4))
                
                # Ensure points are within bounds
                pt1_x = max(0, min(width - 1, pt1_x))
                pt1_y = max(0, min(height - 1, pt1_y))
                pt2_x = max(0, min(width - 1, pt2_x))
                pt2_y = max(0, min(height - 1, pt2_y))
                
                cv2.line(image, (pt1_x, pt1_y), (pt2_x, pt2_y), colors[5], 3)
            
            # Save image
            cv2.imwrite(filepath, image)
            print(f"Created example segmentation image: {filepath}")