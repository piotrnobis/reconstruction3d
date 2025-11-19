from pathlib import Path
def estimate_object_height(mask_depths, umkarton_json_path):
    with open(umkarton_json_path, 'r') as f:
        real_dims = json.load(f)
    real_height = real_dims["height"]
    # Depth difference between umkarton and background corresponds to real_height
    depth_umkarton = mask_depths["umkarton"]
    depth_bg = mask_depths["background"]
    depth_obj = mask_depths["object"]
    # Calculate scale: real_height / (depth_umkarton - depth_bg)
    scale = real_height / (depth_umkarton - depth_bg)
    # Object height: (depth_obj - depth_bg) * scale
    object_height = (depth_obj - depth_bg) * scale
    return object_height

def estimate_object_real_size(bbox_dict, umkarton_json_path):
    with open(umkarton_json_path, 'r') as f:
        real_dims = json.load(f)
    real_width = real_dims["width"]
    real_length = real_dims["length"]
    det_umkarton = bbox_dict.get("umkarton")
    det_object = bbox_dict.get("object")
    if not det_umkarton or not det_object:
        print("Bounding boxes for umkarton or object not found.")
        return None
    scale_width = real_width / det_umkarton[0]
    scale_length = real_length / det_umkarton[1]
    obj_width_real = det_object[0] * scale_width
    obj_length_real = det_object[1] * scale_length
    return {
        "umkarton": {"width": real_width, "length": real_length},
        "object": {"width": obj_width_real, "length": obj_length_real}
    }


def get_rotated_bboxes(seg_path, out_path):
    import cv2
    import numpy as np
    from PIL import Image
    img = Image.open(seg_path).convert('L')
    arr = np.array(img, dtype=np.uint8)
    color_img = np.stack([arr]*3, axis=-1).copy()
    class_values = [85, 170]
    class_names = {85: "object", 170: "umkarton"}
    bbox_dims = {"object": [], "umkarton": []}
    colors = [(0,255,255), (255,0,255)]
    for idx, val in enumerate(class_values):
        mask = (arr == val).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if len(cnt) < 5:
                continue
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (w, h), angle = rect
            width, length = sorted([w, h], reverse=True)
            bbox_dims[class_names[val]].append([width, length])
            box = cv2.boxPoints(rect)
            box = np.intp(box)
            cv2.drawContours(color_img, [box], 0, colors[idx], 10)
    out_img = Image.fromarray(color_img)
    out_img.save(out_path)
    result = {}
    for cname in bbox_dims:
        if bbox_dims[cname]:
            largest = max(bbox_dims[cname], key=lambda x: x[0]*x[1])
            result[cname] = largest
        else:
            result[cname] = None
    return result

"""Compute and print shortest perpendicular distance from Camera 2 to plane.

Plane defined by PlanePose translation (point on plane) and normal from intrinsic ZYX
rotation applied to local +Z. Distance: d = | n · (C - P0) |.
"""
from pathlib import Path
import json
import numpy as np
from PIL import Image
try:
    import cv2
except ImportError:
    cv2 = None
try:
    from transformers import pipeline
except ImportError:  # Defer import error until depth part used
    pipeline = None

CAMERA_02_JSON = Path('data/camera_params/camera_02_parameters.json')


def load_json(path: Path):
    with open(path, 'r') as f:
        return json.load(f)


def rot_zyx(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.radians([rx_deg, ry_deg, rz_deg])
    Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
    Ry = np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
    Rz = np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
    return Rz @ Ry @ Rx


def plane_normal(plane_pose: dict) -> np.ndarray:
    R = rot_zyx(plane_pose['RotX'], plane_pose['RotY'], plane_pose['RotZ'])
    n = R @ np.array([0.0, 0.0, 1.0])
    return n / np.linalg.norm(n)


def compute_perpendicular_distance() -> float:
    params = load_json(CAMERA_02_JSON)
    cam_pose = params['CameraPose']
    plane_pose = params['PlanePose']
    plane_point = np.array([
        plane_pose['TransX'],
        plane_pose['TransY'],
        plane_pose['TransZ']
    ], dtype=float)
    cam_center = np.array([
        cam_pose['TransX'],
        cam_pose['TransY'],
        cam_pose['TransZ']
    ], dtype=float)
    n = plane_normal(plane_pose)
    signed = np.dot(n, cam_center - plane_point)
    if signed < 0:
        n = -n
        signed = -signed
    return float(signed)


def estimate_depth_camera02(image_path: Path, out_dir: Path) -> Path:
    """Run Depth Anything V2 small model and save depth map as PNG & NPY.

    Returns path to saved PNG. Requires transformers & torch.
    """
    if pipeline is None:
        raise RuntimeError("transformers not installed. Please install before depth estimation.")
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=0)
    img = Image.open(image_path).convert('RGB')
    result = pipe(img)
    depth = result["depth"]  # PIL Image
    depth_np = np.array(depth, dtype=np.float32)
    depth_png_path = out_dir / (image_path.stem + "_depth.png")
    depth.save(depth_png_path)
    return depth_png_path


def edge_detection_segmentation(seg_path: Path, out_dir: Path) -> Path:
    """Load grayscale segmentation, print unique values, set dark gray to light gray, detect edges only on light gray and black, save PNG."""
    if cv2 is None:
        raise RuntimeError("opencv-python not installed. Please add it to requirements and install.")
    out_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(seg_path).convert('L')
    arr = np.array(img, dtype=np.uint8)
    # Print unique grayscale values
    unique_vals = np.unique(arr)
    print(f"Unique grayscale values in segmentation image: {unique_vals}")
    # Set all pixels with value 170 to 85
    arr_mod = arr.copy()
    arr_mod[arr_mod == 170] = 85
    # Edge detection on modified image
    edges = cv2.Canny(arr_mod, 100, 200)
    # Thicken edges: dilate with 3x3 kernel
    kernel = np.ones((20, 20), np.uint8)
    thick_edges = cv2.dilate(edges, kernel, iterations=1)
    out_png = out_dir / (seg_path.stem + '_edges.png')
    Image.fromarray(thick_edges).save(out_png)
    return out_png




def process_masks_and_depths(img_path, seg_path):
    # 1. Depth estimation
    out_dir = Path('data/output_temp')
    if img_path.exists() and pipeline is not None:
        depth_png_path = estimate_depth_camera02(img_path, out_dir)
        print(f"Saved depth map to {depth_png_path}")
    else:
        print("Depth image not found or transformers not available; skipping depth estimation.")

    # Load segmentation
    seg_img = Image.open(seg_path).convert('L')
    seg_arr = np.array(seg_img, dtype=np.uint8)
    # Load depth map
    # Automatically derive the depth file pattern from the input image filename
    base_name = img_path.stem  # e.g., 'camera_02_rgb' or any other
    depth_candidates = list(out_dir.glob(f'{base_name}_depth.*'))
    if not depth_candidates:
        print("No depth map found for mask analysis.")
        return
    npy = [p for p in depth_candidates if p.suffix == '.npy']
    if npy:
        depth_arr = np.load(npy[0])
    else:
        depth_img = Image.open(depth_candidates[0]).convert('F')
        depth_arr = np.array(depth_img)

    # 2. Umkarton boundary mask: edges between background (0) and umkarton (170)
    umkarton_mask = (seg_arr == 170).astype(np.uint8)
    background_mask = (seg_arr == 0).astype(np.uint8)
    # Find edges: pixels where umkarton and background are neighbors
    # Use morphological gradient on umkarton mask
    kernel = np.ones((3, 3), np.uint8)
    umkarton_edge = cv2.morphologyEx(umkarton_mask, cv2.MORPH_GRADIENT, kernel)
    # Keep only edges that touch background
    # Dilate background, then AND with umkarton_edge
    background_dil = cv2.dilate(background_mask, kernel, iterations=1)
    umkarton_boundary = np.logical_and(umkarton_edge, background_dil).astype(np.uint8) * 255
    # Thicken the boundary with a 3x3 kernel
    thick_kernel = np.ones((3, 3), np.uint8)
    umkarton_boundary_thick = cv2.dilate(umkarton_boundary, thick_kernel, iterations=1)
    base_name = img_path.stem
    umkarton_boundary_path = out_dir / f'{base_name}_umkarton_boundary_mask.png'
    Image.fromarray(umkarton_boundary_thick).save(umkarton_boundary_path)
    # Use boundary pixels for max depth
    max_depth_umkarton = float(depth_arr[umkarton_boundary_thick > 0].max())

    # 3. Black area (background) mask, average value
    background_mask = (seg_arr == 0)
    avg_depth_bg = float(depth_arr[background_mask].mean())
    bg_mask_path = out_dir / f'{base_name}_background_mask.png'
    Image.fromarray((background_mask * 255).astype(np.uint8)).save(bg_mask_path)
    print(f"Average depth in background mask: {avg_depth_bg}")

    # 4. Object mask, average value
    object_mask = (seg_arr == 85)
    avg_depth_obj = float(depth_arr[object_mask].max())
    obj_mask_path = out_dir / f'{base_name}_object_mask.png'
    Image.fromarray((object_mask * 255).astype(np.uint8)).save(obj_mask_path)
    print(f"Average depth in object mask: {avg_depth_obj}")
    return {
        "umkarton": max_depth_umkarton,
        "background": avg_depth_bg,
        "object": avg_depth_obj
    }

def main():
    import shutil
    output_temp_dir = Path('data/output_temp')
    if output_temp_dir.exists():
        shutil.rmtree(output_temp_dir)
    output_temp_dir.mkdir(parents=True, exist_ok=True)
    import json
    # Process x, y
    img_path = Path('data/images_group/77317734-84f4-4d66-8448-d88f6bdc0b71_rgb.jpeg')
    seg_img_path = Path('data/images_group/77317734-84f4-4d66-8448-d88f6bdc0b71_segmentation.png')
    base_name = seg_img_path.stem.replace('_segmentation','')
    vis_out_path = Path(f'data/output_temp/{base_name}_segmentation_bboxes.png')
    umkarton_json_path = Path('data/umkarton.json')

    # Get the tilted bounding boxes
    bbox_dict = get_rotated_bboxes(seg_img_path, vis_out_path)
    print("Bounding box dimensions (width, length):", bbox_dict)
    real_sizes = estimate_object_real_size(bbox_dict, umkarton_json_path)
    print("Real sizes (width, length):", real_sizes)
    mask_depths = process_masks_and_depths(img_path, seg_img_path)
    print("Depth values:", mask_depths)
    object_height = estimate_object_height(mask_depths, umkarton_json_path)
    print("Object height:", object_height)
    result = {
        "x": real_sizes["object"]["width"],
        "y": real_sizes["object"]["length"],
        "z": object_height
    }
    print("Estimated object dimensions (x, y, z):", result)

    # Save dimensions to output/dimensions.json if not already present
    dimensions_json_path = Path('data/output/dimensions.json')
    dimensions_json_path.parent.mkdir(parents=True, exist_ok=True)
    if dimensions_json_path.exists():
        with open(dimensions_json_path, 'r') as f:
            dimensions_dict = json.load(f)
    else:
        dimensions_dict = {}
    # Use the input image name as key (replace with your logic if needed)
    input_name = seg_img_path.stem.replace('_segmentation','') + '.png'
    # Always overwrite the entry for the current file
    dimensions_dict[input_name] = result
    with open(dimensions_json_path, 'w') as f:
        json.dump(dimensions_dict, f, indent=2)
    print(f"Saved {input_name} dimensions to dimensions.json (overwritten if existed).")
    return result


if __name__ == '__main__':
    main()
