#!/usr/bin/env python3
"""
Test script to validate the 3D reconstruction installation and functionality.
"""

import os
import sys
import tempfile
import shutil
from pathlib import Path

def test_imports():
    """Test that all required modules can be imported."""
    print("Testing imports...")
    
    try:
        import numpy as np
        import cv2
        import open3d as o3d
        import yaml
        from src.camera import CameraManager, CameraIntrinsics, CameraPose
        from src.segmentation import SegmentationProcessor
        from src.reconstruction import Reconstruction3D
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False


def test_camera_functionality():
    """Test camera parameter handling."""
    print("Testing camera functionality...")
    
    try:
        from src.camera import CameraIntrinsics, CameraPose
        
        # Test camera intrinsics
        intrinsics = CameraIntrinsics(800, 800, 320, 240, 640, 480)
        assert intrinsics.fx == 800
        assert intrinsics.K.shape == (3, 3)
        
        # Test camera pose
        import numpy as np
        rotation = np.eye(3)
        translation = np.array([1, 2, 3])
        pose = CameraPose(rotation, translation)
        assert pose.R.shape == (3, 3)
        assert pose.t.shape == (3, 1)
        
        print("✓ Camera functionality working")
        return True
    except Exception as e:
        print(f"✗ Camera test failed: {e}")
        return False


def test_segmentation_functionality():
    """Test segmentation processing."""
    print("Testing segmentation functionality...")
    
    try:
        from src.segmentation import SegmentationProcessor
        
        # Create temporary directory
        with tempfile.TemporaryDirectory() as temp_dir:
            processor = SegmentationProcessor(temp_dir)
            
            # Create test image
            import numpy as np
            import cv2
            
            test_image = np.zeros((100, 100, 3), dtype=np.uint8)
            cv2.circle(test_image, (50, 50), 20, (255, 0, 0), -1)
            
            test_path = os.path.join(temp_dir, "camera_00_segmentation.png")
            cv2.imwrite(test_path, test_image)
            
            # Reload processor
            processor = SegmentationProcessor(temp_dir)
            
            # Test mask generation
            mask = processor.get_segmentation_mask("camera_00")
            assert mask is not None
            assert mask.shape == (100, 100)
            
            print("✓ Segmentation functionality working")
            return True
    except Exception as e:
        print(f"✗ Segmentation test failed: {e}")
        return False


def test_reconstruction_pipeline():
    """Test the complete reconstruction pipeline with minimal data."""
    print("Testing reconstruction pipeline...")
    
    try:
        from src.reconstruction import Reconstruction3D
        
        # Use existing example data if available
        config = {
            'input': {
                'images_path': 'data/images',
                'camera_params_path': 'data/camera_params'
            },
            'output': {
                'path': 'test_output',
                'point_cloud_format': 'ply',
                'mesh_format': 'obj'
            },
            'reconstruction': {
                'feature_detector': 'ORB',
                'max_features': 1000,
                'matcher_type': 'BF',
                'match_ratio_threshold': 0.8,
                'statistical_outlier_removal': False,
                'voxel_downsampling': False,
                'generate_mesh': False
            },
            'visualization': {
                'show_point_cloud': False,
                'show_mesh': False
            }
        }
        
        # Create test output directory
        os.makedirs(config['output']['path'], exist_ok=True)
        
        # Initialize reconstruction
        reconstruction = Reconstruction3D(config)
        
        # Validate components are initialized
        assert reconstruction.camera_manager is not None
        assert reconstruction.segmentation_processor is not None
        
        # Clean up test output
        if os.path.exists(config['output']['path']):
            shutil.rmtree(config['output']['path'])
        
        print("✓ Reconstruction pipeline initialization working")
        return True
    except Exception as e:
        print(f"✗ Reconstruction pipeline test failed: {e}")
        return False


def test_file_io():
    """Test file I/O operations."""
    print("Testing file I/O...")
    
    try:
        import numpy as np
        from src.camera import CameraIntrinsics, CameraPose
        
        # Test camera parameter serialization
        with tempfile.TemporaryDirectory() as temp_dir:
            # Test intrinsics
            intrinsics = CameraIntrinsics(800, 800, 320, 240, 640, 480)
            intrinsics_path = os.path.join(temp_dir, "test_intrinsics.json")
            intrinsics.to_json(intrinsics_path)
            
            loaded_intrinsics = CameraIntrinsics.from_json(intrinsics_path)
            assert loaded_intrinsics.fx == 800
            
            # Test pose
            pose = CameraPose(np.eye(3), np.array([1, 2, 3]))
            pose_path = os.path.join(temp_dir, "test_pose.json")
            pose.to_json(pose_path)
            
            loaded_pose = CameraPose.from_json(pose_path)
            assert np.allclose(loaded_pose.t.flatten(), [1, 2, 3])
        
        print("✓ File I/O working")
        return True
    except Exception as e:
        print(f"✗ File I/O test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("3D Reconstruction Installation Test")
    print("=" * 40)
    
    tests = [
        test_imports,
        test_camera_functionality,
        test_segmentation_functionality,
        test_file_io,
        test_reconstruction_pipeline
    ]
    
    results = []
    for test in tests:
        results.append(test())
        print()
    
    # Summary
    passed = sum(results)
    total = len(results)
    
    print("Test Summary")
    print("=" * 40)
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("✓ All tests passed! Installation is working correctly.")
        print("\nNext steps:")
        print("1. Run: python run_reconstruction.py --create-examples")
        print("2. Run: python run_reconstruction.py --stats")
        return 0
    else:
        print("✗ Some tests failed. Please check the error messages above.")
        return 1


if __name__ == '__main__':
    sys.exit(main())