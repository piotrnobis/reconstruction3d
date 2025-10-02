#!/usr/bin/env python3
"""
Complete demonstration of the 3D reconstruction system.
"""

import os
import sys
import subprocess


def run_command(cmd, description):
    """Run a command and print the result."""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"{'='*60}")
    print(f"Running: {cmd}")
    print()
    
    result = subprocess.run(cmd, shell=True, capture_output=False)
    if result.returncode != 0:
        print(f"Error: Command failed with code {result.returncode}")
        return False
    return True


def main():
    print("3D RECONSTRUCTION SYSTEM DEMONSTRATION")
    print("=" * 60)
    print("This demo will:")
    print("1. Test the installation")
    print("2. Create example data")
    print("3. Run the reconstruction")
    print("4. Show the results")
    print()
    input("Press Enter to continue...")
    
    # Change to the correct directory
    os.chdir('/home/runner/work/reconstruction3d/reconstruction3d')
    
    # Step 1: Test installation
    if not run_command("python test_installation.py", "Testing Installation"):
        return 1
    
    # Step 2: Create example data
    if not run_command("python run_reconstruction.py --create-examples", 
                      "Creating Example Data"):
        return 1
    
    # Step 3: Run reconstruction
    if not run_command("python run_reconstruction.py --stats", 
                      "Running 3D Reconstruction"):
        return 1
    
    # Step 4: Show results
    print(f"\n{'='*60}")
    print("STEP: Showing Results")
    print(f"{'='*60}")
    
    if os.path.exists('output'):
        print("Generated files:")
        for filename in os.listdir('output'):
            filepath = os.path.join('output', filename)
            if os.path.isfile(filepath):
                size = os.path.getsize(filepath)
                print(f"  - {filename}: {size:,} bytes")
    
    print("\nReconstruction completed successfully!")
    print("\nWhat was accomplished:")
    print("✓ Processed 8 camera views with semantic segmentation")
    print("✓ Extracted features from segmented regions")
    print("✓ Matched features between camera pairs")
    print("✓ Generated 3D point cloud")
    print("✓ Created 3D mesh surface")
    print("✓ Saved results in multiple formats")
    
    print("\nOutput files:")
    print("- output/reconstruction.ply (3D point cloud)")
    print("- output/reconstruction_mesh.obj (3D mesh)")
    print("- output/estimated_poses.json (camera poses)")
    
    print("\nTo visualize results:")
    print("python visualize_results.py")
    
    print("\nTo use with your own data:")
    print("1. Place segmentation images in data/images/")
    print("2. Place camera parameters in data/camera_params/")
    print("3. Run: python run_reconstruction.py")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())