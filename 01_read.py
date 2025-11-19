import numpy as np
import json
from typing import Dict, Tuple
from pathlib import Path
from dataclasses import dataclass

# OpenCV and SciPy imports for fisheye model and Euler handling
try:
    import cv2
except ImportError:
    cv2 = None  # Will raise later if undistortion requested
try:
    from scipy.spatial.transform import Rotation
except ImportError:
    Rotation = None  # Will raise later if rotation conversion requested

class CameraSetup:
    """Handle camera calibration and pose for 3D reconstruction with cropped images.

    HALCON (area_scan_division) -> OpenCV conversions applied:
    1. fx = Focus / Sx, fy = Focus / Sy
    2. Principal point shift for ROI: cx_crop = cx - roi_offset_x, cy_crop = cy - roi_offset_y
    3. Distortion model: division model parameter kappa mapped to OpenCV fisheye k1 (others zero)
       dist_coeffs_fisheye = [kappa, 0, 0, 0]
    4. Extrinsics: RotX,RotY,RotZ (degrees, XYZ order) -> Rotation.from_euler('xyz', ...).as_matrix()
    5. Provide K_full and K_crop matrices; all ray/backprojection uses K_crop.
    6. Fisheye undistortion via cv2.fisheye.undistortPoints.
    7. Optional image rotation correction if 'rotation_angle' provided (+/-90 logic).
    """
    
    def __init__(self, camera_data: Dict):
        self.original_data = camera_data
        # Intrinsics
        self.K_full = None  # Full intrinsic (uncropped)
        self.K_crop = None  # Cropped intrinsic
        # Extrinsics
        self.R = None
        self.t = None
        # Projection matrix for cropped image
        self.P = None
        # ROI info
        self.crop_offset = None
        self.cropped_size = None
        # Distortion (fisheye)
        self.dist_coeffs_fisheye = None  # [k1,k2,k3,k4]
        self.kappa = None
        # Optional overall image rotation correction (+/-90 deg)
        self.rotation_angle = None
        # Original image size
        self.original_size = None
        # Plane pose
        self.plane_R = None
        self.plane_t = None
        self.plane_normal_world = None
        self.plane_origin_world = None
        self.plane_normal_flipped = False
        self.plane_normal_dot_to_camera = None
        # Parse and build all matrices
        self._parse_camera_data()
    
    def _parse_camera_data(self):
        """Parse the JSON camera data and create matrices"""
        if Rotation is None:
            raise ImportError("scipy is required for Euler rotation conversion. Please install scipy.")
        params = self.original_data["CameraParameters"]
        pose = self.original_data["CameraPose"]
        plane_pose = self.original_data["PlanePose"]
        roi = self.original_data["ROI"]
        self.rotation_angle = self.original_data.get("rotation_angle", None)
        
        # Build intrinsic matrix K from parameters
        # K = [[fx, 0, cx],
        #      [0, fy, cy],
        #      [0,  0,  1]]
        
        # Focal lengths in pixels
        fx = params["Focus"] / params["Sx"]
        fy = params["Focus"] / params["Sy"]
        
        cx = params["Cx"]
        cy = params["Cy"]
        self.K_full = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ])
        
        # Adjust intrinsics for cropped image
        self.crop_offset = np.array([roi["roi_offset_x"], roi["roi_offset_y"]])
        self.cropped_size = (roi["roi_width"], roi["roi_height"])
        
        cx_crop = cx - roi["roi_offset_x"]
        cy_crop = cy - roi["roi_offset_y"]
        self.K_crop = np.array([
            [fx, 0, cx_crop],
            [0, fy, cy_crop],
            [0, 0, 1]
        ])
        
        # --- HALCON Extrinsics Interpretation ---
        # HALCON pose [Tx,Ty,Tz,Rx,Ry,Rz] means: point_cam -> rotate Rx->Ry->Rz (XYZ order) -> translate -> point_world.
        # So we obtain world_from_cam rotation R_wc = R_xyz, translation t_wc = [Tx,Ty,Tz].
        # OpenCV projection expects cam_from_world (R_cw) and t_cw where X_cam = R_cw * (X_world) + t_cw.
        # Relationship:
        #   X_world = R_wc * X_cam + t_wc
        #   X_cam = R_wc^T * (X_world - t_wc) = R_cw * X_world + t_cw with R_cw = R_wc^T and t_cw = -R_wc^T * t_wc
        R_wc = Rotation.from_euler('xyz', [pose["RotX"], pose["RotY"], pose["RotZ"]], degrees=True).as_matrix()
        t_wc = np.array([pose["TransX"], pose["TransY"], pose["TransZ"]], dtype=float).reshape(3,1)
        self.R = R_wc.T               # cam_from_world rotation
        self.t = -self.R @ t_wc        # cam_from_world translation
        self.camera_center_world = t_wc  # Store original HALCON translation as camera center in world
        # Projection matrix P = K * [R | t]
        self.P = self.K_crop @ np.hstack([self.R, self.t])
        
        # Store other parameters
        self.kappa = params["Kappa"]  # Division (fisheye) distortion parameter
        # Map HALCON division model to OpenCV fisheye coefficients: k1=kappa, others 0
        self.dist_coeffs_fisheye = np.array([self.kappa, 0.0, 0.0, 0.0], dtype=float)
        self.original_size = (params["ImageWidth"], params["ImageHeight"])
        
        # Parse plane pose (surface the object sits on)
        # Plane pose also given as world_from_plane (same HALCON semantics)
        R_wp = Rotation.from_euler('xyz', [plane_pose["RotX"], plane_pose["RotY"], plane_pose["RotZ"]], degrees=True).as_matrix()
        t_wp = np.array([
            plane_pose["TransX"],
            plane_pose["TransY"],
            plane_pose["TransZ"]
        ], dtype=float).reshape(3,1)
        self.plane_R_world = R_wp  # world_from_plane
        self.plane_t = t_wp        # plane origin in world
        
        # Plane normal in world coordinates (assuming plane is XY in its local frame)
        # Normal points up (positive Z in plane's local coordinate system)
        plane_normal_local = np.array([0, 0, 1]).reshape(3, 1)
        self.plane_normal_world = self.plane_R_world @ plane_normal_local
        # Plane origin in world coordinates
        self.plane_origin_world = self.plane_t

        # --- Diagnostic: ensure plane normal faces the camera (optional flip) ---
        cam_center = self.camera_center_world  # already world coordinates
        # Dot product indicates if normal points toward camera center (>0 desired)
        dot_to_camera = float(np.dot(self.plane_normal_world.flatten(), (cam_center - self.plane_origin_world).flatten()))
        self.plane_normal_flipped = False
        if dot_to_camera < 0:
            # Flip the normal so "positive distance" means towards camera
            self.plane_normal_world *= -1
            self.plane_normal_flipped = True
        self.plane_normal_dot_to_camera = dot_to_camera
    
    # Legacy method kept for compatibility (unused now but retained for reference)
    def _euler_to_rotation_matrix(self, rx, ry, rz):
        return Rotation.from_euler('xyz', [np.degrees(rx), np.degrees(ry), np.degrees(rz)], degrees=True).as_matrix()
    
    def project_3d_to_2d(self, points_3d: np.ndarray, apply_distortion: bool = True) -> np.ndarray:
        """
        Project 3D points to 2D image coordinates (cropped image)
        
        Args:
            points_3d: Nx3 array of 3D points in world coordinates
        
        Returns:
            Nx2 array of 2D points in cropped image coordinates
        """
        if points_3d.shape[1] != 3:
            raise ValueError("points_3d must be Nx3")
        
        # Convert to homogeneous coordinates
        points_3d_h = np.hstack([points_3d, np.ones((points_3d.shape[0], 1))])
        
        # Project using P matrix
        points_2d_h = (self.P @ points_3d_h.T).T
        points_2d = points_2d_h[:, :2] / points_2d_h[:, 2:3]
        if apply_distortion and cv2 is not None:
            # Apply fisheye distortion manually using cv2.fisheye.projectPoints-like logic
            # Convert to normalized camera coordinates
            pts_norm = (np.linalg.inv(self.K_crop) @ np.hstack([points_2d, np.ones((points_2d.shape[0], 1))]).T).T[:, :2]
            x = pts_norm[:, 0]
            y = pts_norm[:, 1]
            r2 = x*x + y*y
            k1 = self.dist_coeffs_fisheye[0]
            # Division model: r_distorted = r / (1 + k1 r^2)
            # So scaling factor s = 1 / (1 + k1 r^2)
            s = 1.0 / (1.0 + k1 * r2)
            x_d = x * s
            y_d = y * s
            pts_d = np.stack([x_d, y_d], axis=1)
            # Back to pixels
            pts_pix = (self.K_crop @ np.hstack([pts_d, np.ones((pts_d.shape[0], 1))]).T).T
            points_2d = pts_pix[:, :2] / pts_pix[:, 2:3]
        return points_2d
    
    def backproject_2d_to_ray(self, points_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Backproject 2D points to 3D rays in world coordinates
        
        Args:
            points_2d: Nx2 array of 2D points in cropped image coordinates
        
        Returns:
            ray_origins: Nx3 camera center in world coordinates
            ray_directions: Nx3 normalized ray directions in world coordinates
        """
        if points_2d.shape[1] != 2:
            raise ValueError("points_2d must be Nx2")
        
        # Convert to homogeneous coordinates
        points_2d_h = np.hstack([points_2d, np.ones((points_2d.shape[0], 1))])
        # Undistort using fisheye model if cv2 available
        if cv2 is None:
            raise ImportError("opencv-python required for fisheye undistortion.")
        pts = points_2d.reshape(-1, 1, 2).astype(np.float64)
        # cv2.fisheye.undistortPoints returns normalized coordinates
        undist_norm = cv2.fisheye.undistortPoints(pts, self.K_crop, self.dist_coeffs_fisheye, P=self.K_crop)
        # Ensure shape (N,1,2) -> (N,2)
        undist_arr = undist_norm.reshape(-1, 2)
        # Convert to camera coordinates (append z=1)
        points_cam = np.concatenate([undist_arr, np.ones((undist_arr.shape[0], 1))], axis=1).T
        ray_directions_cam = points_cam / np.linalg.norm(points_cam, axis=0)
        
        # Transform to world coordinates
        ray_directions_world = (self.R.T @ ray_directions_cam).T
        
        # Camera center in world coordinates
        camera_center = -self.R.T @ self.t
        ray_origins = np.tile(camera_center.T, (points_2d.shape[0], 1))
        
        return ray_origins, ray_directions_world
    
    def get_camera_center(self) -> np.ndarray:
        """Get camera center in world coordinates"""
        return self.camera_center_world
    
    def intersect_ray_with_plane(self, points_2d: np.ndarray) -> np.ndarray:
        """
        Intersect rays from 2D points with the reference plane
        
        Args:
            points_2d: Nx2 array of 2D points in cropped image coordinates
        
        Returns:
            Nx3 array of 3D points where rays intersect the plane
        """
        ray_origins, ray_directions = self.backproject_2d_to_ray(points_2d)
        
        # Plane equation: n · (p - p0) = 0
        # Ray equation: p = o + t*d
        # Solve for t: n · (o + t*d - p0) = 0
        # t = n · (p0 - o) / (n · d)
        
        n = self.plane_normal_world.flatten()
        p0 = self.plane_origin_world.flatten()
        
        intersections = []
        for i in range(len(points_2d)):
            o = ray_origins[i]
            d = ray_directions[i]
            
            denominator = np.dot(n, d)
            if abs(denominator) < 1e-6:
                # Ray is parallel to plane
                intersections.append(np.array([np.nan, np.nan, np.nan]))
            else:
                t = np.dot(n, p0 - o) / denominator
                intersection = o + t * d
                intersections.append(intersection)
        
        return np.array(intersections)
    
    def distance_point_to_plane(self, points_3d: np.ndarray) -> np.ndarray:
        """
        Calculate signed distance from 3D points to the plane
        Positive = above plane, Negative = below plane
        
        Args:
            points_3d: Nx3 array of 3D points
        
        Returns:
            N array of signed distances
        """
        n = self.plane_normal_world.flatten()
        p0 = self.plane_origin_world.flatten()
        
        # Distance = n · (p - p0)
        distances = np.dot(points_3d - p0, n)
        return distances
    
    def print_summary(self, camera_name: str):
        """Print camera setup summary"""
        print(f"\n{'='*50}")
        print(f"Camera: {camera_name}")
        print(f"{'='*50}")
        print(f"\nOriginal Image Size: {self.original_size}")
        print(f"Cropped Image Size: {self.cropped_size}")
        print(f"Crop Offset: {self.crop_offset}")
        print(f"\nIntrinsic Matrix (Full):")
        print(self.K_full)
        print(f"\nIntrinsic Matrix (Cropped):")
        print(self.K_crop)
        print(f"\nFisheye Distortion Coeffs [k1,k2,k3,k4]: {self.dist_coeffs_fisheye}")
        if self.rotation_angle is not None:
            print(f"Optional image rotation correction (degrees): {self.rotation_angle}")
        print(f"\nRotation Matrix:")
        print(self.R)
        print(f"\nTranslation Vector:")
        print(self.t.T)
        print(f"\nCamera Center (World): {self.get_camera_center().flatten()}")
        print(f"\nRadial Distortion (Kappa): {self.kappa}")
        print(f"\n--- Reference Plane ---")
        print(f"Plane Origin (World): {self.plane_origin_world.flatten()}")
        print(f"Plane Normal (World): {self.plane_normal_world.flatten()}")
        print(f"Plane normal dot(camera_center - plane_origin): {self.plane_normal_dot_to_camera:.6f}")
        if self.plane_normal_flipped:
            print("Plane normal was flipped to face the camera (dot was negative).")
        
        # Distance from camera to plane
        cam_center = self.get_camera_center().flatten()
        n = self.plane_normal_world.flatten()
        p0 = self.plane_origin_world.flatten()
        dist_to_plane = np.dot(n, cam_center - p0)
        print(f"Camera distance to plane: {dist_to_plane:.4f} meters")

    def undistort_points(self, pts_2d: np.ndarray) -> np.ndarray:
        """Undistort pixel coordinates using fisheye model; returns undistorted pixels (same shape)."""
        if cv2 is None:
            raise ImportError("opencv-python required for fisheye undistortion.")
        pts = pts_2d.reshape(-1, 1, 2).astype(np.float64)
        undist = cv2.fisheye.undistortPoints(pts, self.K_crop, self.dist_coeffs_fisheye, P=self.K_crop)
        return undist.reshape(-1, 2)

    def apply_rotation_to_image(self, image: np.ndarray) -> np.ndarray:
        """Apply optional rotation correction (+/-90 deg) if rotation_angle specified.
        rotation_angle convention:
          - If -90 in metadata: undo by rotating +90 deg clockwise (cv2.rotate CLOCKWISE)
          - If +90 in metadata: undo by rotating -90 deg clockwise (cv2.rotate COUNTERCLOCKWISE)
        Otherwise returns image unchanged.
        """
        if self.rotation_angle is None or cv2 is None:
            return image
        if self.rotation_angle == -90:
            return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        if self.rotation_angle == 90:
            return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return image


def triangulate_point(cam1: CameraSetup, cam2: CameraSetup, 
                      pt1: np.ndarray, pt2: np.ndarray) -> np.ndarray:
    """
    Triangulate a 3D point from two camera views using DLT
    
    Args:
        cam1, cam2: Camera setups
        pt1, pt2: 2D points in each camera (cropped coordinates)
    
    Returns:
        3D point in world coordinates
    """
    # Build the linear system A * X = 0
    A = np.array([
        pt1[0] * cam1.P[2, :] - cam1.P[0, :],
        pt1[1] * cam1.P[2, :] - cam1.P[1, :],
        pt2[0] * cam2.P[2, :] - cam2.P[0, :],
        pt2[1] * cam2.P[2, :] - cam2.P[1, :]
    ])
    
    # Solve using SVD
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    X = X / X[3]  # Normalize homogeneous coordinates
    
    return X[:3]


def load_camera_data(filepath: str) -> Dict:
    """
    Load camera data from JSON file
    
    Args:
        filepath: Path to the JSON file containing camera parameters
    
    Returns:
        Dictionary containing camera data
    """
    with open(filepath, 'r') as f:
        return json.load(f)
    

def estimate_depth_from_plane(cam: CameraSetup, points_2d: np.ndarray) -> np.ndarray:
    """
    Estimate depth by intersecting rays with the reference plane
    This gives initial depth estimates for points on the surface
    
    Args:
        cam: Camera setup
        points_2d: Nx2 array of 2D points in cropped image
    
    Returns:
        N array of depths (distance from camera to intersection point)
    """
    intersections = cam.intersect_ray_with_plane(points_2d)
    cam_center = cam.get_camera_center().flatten()
    
    depths = np.linalg.norm(intersections - cam_center, axis=1)
    return depths


# Example usage
if __name__ == "__main__":
    # Load camera data from JSON files
    try:
        camera_01_data = load_camera_data("data/camera_params/camera_01_parameters.json")
        camera_02_data = load_camera_data("data/camera_params/camera_02_parameters.json")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("\nUsing example data instead...\n")
        
        # Fallback to hardcoded data for demonstration
        camera_01_data = {
            "CameraParameters": {
                "Focus": 0.0080795,
                "Kappa": -1125.39,
                "Sx": 2.41595e-6,
                "Sy": 2.4e-6,
                "Cx": 2753.72,
                "Cy": 1819.39,
                "ImageWidth": 5496,
                "ImageHeight": 3672
            },
            "CameraPose": {
                "TransX": 0.0,
                "TransY": 0.0,
                "TransZ": 0.0,
                "RotX": 0.0,
                "RotY": 0.0,
                "RotZ": 0.0
            },
            "PlanePose": {
                "TransX": -0.0429655,
                "TransY": -0.157454,
                "TransZ": 1.05889,
                "RotX": 2.05455,
                "RotY": 310.759,
                "RotZ": 78.076
            },
            "ROI": {
                "roi_offset_x": 2240,
                "roi_offset_y": 912,
                "roi_width": 1104,
                "roi_height": 1440
            }
        }
        
        camera_02_data = {
            "CameraParameters": {
                "Focus": 0.0164406,
                "Kappa": -71.507,
                "Sx": 2.39611e-06,
                "Sy": 2.4e-06,
                "Cx": 2672.72,
                "Cy": 1777.48,
                "ImageWidth": 5496,
                "ImageHeight": 3672
            },
            "CameraPose": {
                "TransX": 0.777,
                "TransY": -0.142909,
                "TransZ": 0.395571,
                "RotX": 344.866,
                "RotY": 305.44,
                "RotZ": 152.917
            },
            "PlanePose": {
                "TransX": -0.0429655,
                "TransY": -0.157454,
                "TransZ": 1.05889,
                "RotX": 2.05455,
                "RotY": 310.759,
                "RotZ": 78.076
            },
            "ROI": {
                "roi_offset_x": 0,
                "roi_offset_y": 696,
                "roi_width": 2856,
                "roi_height": 2696
            }
        }
    
    # Create camera setups
    cam01 = CameraSetup(camera_01_data)
    cam02 = CameraSetup(camera_02_data)
    
    # Print summaries
    cam01.print_summary("Camera 01")
    cam02.print_summary("Camera 02")
    
    # Check if planes are consistent (should be the same physical plane)
    print(f"\n{'='*50}")
    print("Plane Consistency Check")
    print(f"{'='*50}")
    plane_origin_diff = np.linalg.norm(cam01.plane_origin_world - cam02.plane_origin_world)
    plane_normal_diff = np.linalg.norm(cam01.plane_normal_world - cam02.plane_normal_world)
    print(f"Plane origin difference: {plane_origin_diff:.6f} meters")
    print(f"Plane normal difference: {plane_normal_diff:.6f} (should be ~0)")
    
    # Example: Intersect image center with plane
    print(f"\n{'='*50}")
    print("Example: Ray-Plane Intersection")
    print(f"{'='*50}")
    
    center_cam01 = np.array([[cam01.cropped_size[0]/2, cam01.cropped_size[1]/2]])
    intersection_cam01 = cam01.intersect_ray_with_plane(center_cam01)[0]
    print(f"\nImage center in Camera 01: {center_cam01[0]}")
    print(f"Intersection with plane: {intersection_cam01}")
    
    depth_estimate = estimate_depth_from_plane(cam01, center_cam01)[0]
    print(f"Estimated depth to plane: {depth_estimate:.4f} meters")
    
    # Example: Triangulate a point
    print(f"\n{'='*50}")
    print("Example: Triangulation")
    print(f"{'='*50}")
    
    # Suppose we have corresponding points in the cropped images
    pt_cam01 = np.array([552, 720])  # Center of camera 01 cropped image
    pt_cam02 = np.array([1428, 1348])  # Corresponding point in camera 02
    
    point_3d = triangulate_point(cam01, cam02, pt_cam01, pt_cam02)
    print(f"\n2D point in Camera 01 (cropped): {pt_cam01}")
    print(f"2D point in Camera 02 (cropped): {pt_cam02}")
    print(f"Triangulated 3D point: {point_3d}")
    
    # Check if point is above the plane (it should be!)
    dist_to_plane = cam01.distance_point_to_plane(point_3d.reshape(1, -1))[0]
    print(f"Distance above plane: {dist_to_plane:.4f} meters")
    if dist_to_plane < 0:
        print("⚠️  Warning: Point is BELOW the surface plane!")
    elif dist_to_plane < 0.001:
        print("✓ Point is on the surface plane")
    else:
        print("✓ Point is above the surface plane (object height)")
    
    # Verify by reprojecting
    pt_cam01_reproj = cam01.project_3d_to_2d(point_3d.reshape(1, -1))[0]
    pt_cam02_reproj = cam02.project_3d_to_2d(point_3d.reshape(1, -1))[0]
    
    print(f"\nReprojection to Camera 01: {pt_cam01_reproj}")
    print(f"Reprojection error: {np.linalg.norm(pt_cam01 - pt_cam01_reproj):.4f} pixels")
    print(f"\nReprojection to Camera 02: {pt_cam02_reproj}")
    print(f"Reprojection error: {np.linalg.norm(pt_cam02 - pt_cam02_reproj):.4f} pixels")
    
    # Baseline between cameras
    baseline = np.linalg.norm(cam01.get_camera_center() - cam02.get_camera_center())
    print(f"\nBaseline between cameras: {baseline:.4f} meters")