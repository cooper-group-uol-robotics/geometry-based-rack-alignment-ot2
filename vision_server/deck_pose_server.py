"""
Deck pose estimation server.

Runs on the vision PC. Estimates the 6DoF pose of the recessed rounded
rectangle machined into the OT-2 deck (104 mm x 28 mm), which the robot uses
as its global reference for the deck. Nothing is stuck to the instrument: the
feature is part of it, so the offsets from the feature to each slot stay
valid unless the deck itself changes.

SAM 3 segments the feature, a minimum-area rectangle gives four ordered
corners, and solvePnP with SOLVEPNP_IPPE (chosen because the points are
coplanar) returns the pose.

    POST /pose     {"rgb": ..., "depth": ..., "camera_params": {...}}
    GET  /health

Coordinate Frame:
- X-axis (RED):   SHORT edge (2.8 cm) - vertical in typical orientation
- Y-axis (GREEN): LONG edge (10.4 cm) - horizontal in typical orientation
- Z-axis (BLUE):  Normal to surface (toward camera)
- Origin: center of marker

Returns:
- 4x4 transformation matrix
- Detailed info dict with quality metrics
- Optional visualization images

Usage:
    python deck_pose_server.py
"""

from flask import Flask, request, jsonify
import numpy as np
import cv2
from PIL import Image
import io
import base64
import torch
from scipy.spatial.transform import Rotation as R_scipy
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

import os

HOST = os.environ.get("DECK_POSE_HOST", "0.0.0.0")
PORT = int(os.environ.get("DECK_POSE_PORT", "4001"))

app = Flask(__name__)

# Global SAM3 model
SAM3_MODEL = None
SAM3_PROCESSOR = None


def init_sam3():
    """Initialize SAM3 model."""
    global SAM3_MODEL, SAM3_PROCESSOR
    
    if SAM3_MODEL is None:
        print("Loading SAM3 model...")
        SAM3_MODEL = build_sam3_image_model()
        SAM3_PROCESSOR = Sam3Processor(SAM3_MODEL)
        print("SAM 3 model loaded")


def order_corners_by_geometry(box, rect_center, rect_angle):
    """
    Order corners based on rectangle's own geometry (rotation-invariant).
    
    Uses the rectangle's angle to determine which corner is which,
    regardless of how rotated it is in the image.
    
    Args:
        box: 4 corners from cv2.boxPoints() [shape: (4, 2)]
        rect_center: Center point from minAreaRect
        rect_angle: Angle from minAreaRect
    
    Returns:
        Ordered corners: [TL, TR, BR, BL] in rectangle's local frame
    """
    # Convert angle to radians
    angle_rad = np.deg2rad(rect_angle)
    
    # Rectangle's local X and Y axes in image coordinates
    local_x = np.array([np.cos(angle_rad), np.sin(angle_rad)])
    local_y = np.array([-np.sin(angle_rad), np.cos(angle_rad)])
    
    # Project each corner onto rectangle's local axes
    corners_local = []
    for corner in box:
        vec = corner - rect_center  # Vector from center to corner
        x_coord = np.dot(vec, local_x)  # Project onto local X
        y_coord = np.dot(vec, local_y)  # Project onto local Y
        corners_local.append((corner, x_coord, y_coord))
    
    # Sort by local coordinates
    # TL: x < 0, y < 0
    # TR: x > 0, y < 0
    # BR: x > 0, y > 0
    # BL: x < 0, y > 0
    
    top_left = None
    top_right = None
    bottom_right = None
    bottom_left = None
    
    for corner, x, y in corners_local:
        if x < 0 and y < 0:
            top_left = corner
        elif x > 0 and y < 0:
            top_right = corner
        elif x > 0 and y > 0:
            bottom_right = corner
        elif x < 0 and y > 0:
            bottom_left = corner
    
    # Fallback: if any corner not assigned (shouldn't happen), use distance-based
    if any(c is None for c in [top_left, top_right, bottom_right, bottom_left]):
        # Sort by angle around center
        angles = []
        for corner in box:
            vec = corner - rect_center
            angle = np.arctan2(vec[1], vec[0])
            angles.append((corner, angle))
        
        angles.sort(key=lambda x: x[1])
        corners_sorted = [c for c, a in angles]
        
        # Rotate list to start with "top-left" (most negative angle in local frame)
        # This is a backup and may not be perfect, but better than nothing
        return np.array(corners_sorted, dtype=np.float32)
    
    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def estimate_pose(rgb_image, depth_image, camera_params, prompt="rounded rectangle",
                 real_width_m=0.104, real_height_m=0.028, return_visualization=True):
    """
    Estimate 6DoF pose using solvePnP (like ArUco markers).
    
    Coordinate Frame:
    - X-axis: SHORT edge (2.8 cm, typically vertical)
    - Y-axis: LONG edge (10.4 cm, typically horizontal)
    - Z-axis: Normal to surface (toward camera)
    
    Args:
        rgb_image: RGB image (H, W, 3) uint8
        depth_image: Depth image (H, W) uint16 in mm
        camera_params: dict with fx, fy, cx, cy, depth_scale
        prompt: SAM3 text prompt
        real_width_m: LONG edge in meters (10.4cm)
        real_height_m: SHORT edge in meters (2.8cm)
        return_visualization: bool, whether to generate visualization images
    
    Returns:
        T: 4x4 transformation matrix (camera to object frame)
        info: dict with position, orientation, quality metrics
        vis_images: dict of visualization images (if requested)
    """
    
    # Camera intrinsics
    fx = camera_params['fx']
    fy = camera_params['fy']
    cx = camera_params['cx']
    cy = camera_params['cy']
    depth_scale = camera_params.get('depth_scale', 0.001)  # mm to meters
    
    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=np.float64)
    
    dist_coeffs = np.zeros(5)
    
    # Get mask from SAM3
    # Convert numpy array to PIL Image if needed
    if isinstance(rgb_image, np.ndarray):
        rgb_pil = Image.fromarray(rgb_image)
    else:
        rgb_pil = rgb_image
    
    with torch.inference_mode():
        state = SAM3_PROCESSOR.set_image(rgb_pil)
        output = SAM3_PROCESSOR.set_text_prompt(state=state, prompt=prompt)
    
    masks = output.get("masks")
    if masks is None or len(masks) == 0:
        raise ValueError("SAM3 did not detect any mask")
    
    # Get first mask
    mask = masks[0][0].cpu().numpy() if len(masks[0].shape) == 3 else masks[0].cpu().numpy()
    if mask.dtype != np.uint8:
        mask = (mask > 0.5).astype(np.uint8) * 255
    
    # Find rectangle corners
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No contours found in mask")
    
    contour = max(contours, key=cv2.contourArea)
    
    # Fit minimum area rectangle
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    box = np.array(box, dtype=np.float32)
    
    center_2d = np.array(rect[0])
    width, height = rect[1]
    angle = rect[2]
    
    # Ensure width > height (width = LONG edge in pixels)
    if width < height:
        width, height = height, width
        angle += 90
    
    # Order corners consistently: TL, TR, BR, BL (rotation-invariant)
    corners_2d = order_corners_by_geometry(box, center_2d, angle)
    
    # Get depth estimate
    mask_coords = np.where(mask > 0)
    if len(mask_coords[0]) == 0:
        raise ValueError("Empty mask!")
    
    # Get depth from sensor (median for robustness)
    mask_depths = depth_image[mask_coords] * depth_scale
    valid_depths = mask_depths[(mask_depths > 0) & (mask_depths < 10.0)]
    depth_from_sensor = float(np.median(valid_depths)) if len(valid_depths) else None

    # Cross-check the sensor against the size the feature should appear, given
    # its known dimensions. This catches depth noise and dropouts on the shiny
    # deck, and is the only estimate available when there is no depth at all.
    width_px = np.linalg.norm(corners_2d[1] - corners_2d[0])
    height_px = np.linalg.norm(corners_2d[2] - corners_2d[1])

    # depth = (real_size * focal_length) / pixel_size
    depth_from_width = real_width_m * fx / width_px
    depth_from_height = real_height_m * fy / height_px
    depth_from_geometry = (depth_from_width + depth_from_height) / 2

    if depth_from_sensor is None:
        # Whole feature fell in a depth hole, or a plain RGB image was sent.
        # The geometric estimate stands on its own here.
        depth_estimate = depth_from_geometry
        depth_source = "geometry (no depth available)"
        depth_error = 0.0
    else:
        depth_error = abs(depth_from_sensor - depth_from_geometry)
        # Prefer geometry when the sensor disagrees by more than 5 mm.
        if depth_error > 0.005:
            depth_estimate = depth_from_geometry
            depth_source = "geometry"
        else:
            depth_estimate = depth_from_sensor
            depth_source = "sensor"
    
    # Define 3D object points
    # CRITICAL: Corner ordering must match image ordering!
    # Rectangle in typical orientation:
    #   - LONG edge (10.4cm, Y-axis) runs horizontally (left-right)
    #   - SHORT edge (2.8cm, X-axis) runs vertically (top-bottom)
    
    S = real_height_m / 2.0  # SHORT (1.4 cm) - X axis
    L = real_width_m / 2.0   # LONG (5.2 cm) - Y axis
    
    # Moving from TL to TR: Y changes (horizontal, along long edge)
    # Moving from TL to BL: X changes (vertical, along short edge)
    object_points_3d = np.array([
        [-S, -L, 0],  # Top-left:     top + left
        [-S,  L, 0],  # Top-right:    top + right (Y changes)
        [ S,  L, 0],  # Bottom-right: bottom + right
        [ S, -L, 0],  # Bottom-left:  bottom + left
    ], dtype=np.float64)
    
    # Solve PnP (like ArUco markers!)
    success, rvec, tvec = cv2.solvePnP(
        object_points_3d,
        corners_2d,
        K,
        dist_coeffs,
        flags=cv2.SOLVEPNP_IPPE  # Best for planar objects
    )
    
    if not success:
        raise ValueError("solvePnP failed!")
    
    R_mat, _ = cv2.Rodrigues(rvec)
    
    # Build transformation matrix
    T = np.eye(4)
    T[:3, :3] = R_mat
    T[:3, 3] = tvec.flatten()
    
    position = tvec.flatten()
    
    # Extract orientation
    rotation = R_scipy.from_matrix(R_mat)
    euler = rotation.as_euler('xyz', degrees=True)
    quat = rotation.as_quat()
    
    # Extract axes
    x_axis = R_mat[:, 0]  # SHORT edge direction
    y_axis = R_mat[:, 1]  # LONG edge direction
    z_axis = R_mat[:, 2]  # Normal to surface
    
    # Calculate reprojection error (quality metric)
    projected_corners, _ = cv2.projectPoints(
        object_points_3d,
        rvec,
        tvec,
        K,
        dist_coeffs
    )
    projected_corners = projected_corners.reshape(-1, 2)
    
    reprojection_errors = np.linalg.norm(corners_2d - projected_corners, axis=1)
    mean_reprojection_error = float(np.mean(reprojection_errors))
    
    # Good: <2px, Acceptable: 2-5px, Poor: >5px
    
    # Prepare 2D axis directions for visualization
    axis_length_3d = 0.05  # 5cm axes
    
    origin_3d = position
    x_end_3d = origin_3d + axis_length_3d * x_axis
    y_end_3d = origin_3d + axis_length_3d * y_axis
    z_end_3d = origin_3d + axis_length_3d * z_axis
    
    def project_3d_to_2d(pt):
        p = K @ pt
        if p[2] > 0:
            return np.array([p[0]/p[2], p[1]/p[2]])
        return None
    
    origin_2d = project_3d_to_2d(origin_3d)
    x_end_2d = project_3d_to_2d(x_end_3d)
    y_end_2d = project_3d_to_2d(y_end_3d)
    
    # Compute 2D axis directions
    if origin_2d is not None and x_end_2d is not None:
        x_axis_2d = x_end_2d - origin_2d
        x_axis_2d = x_axis_2d / np.linalg.norm(x_axis_2d)
    else:
        x_axis_2d = np.array([0, 1])  # Default: down
    
    if origin_2d is not None and y_end_2d is not None:
        y_axis_2d = y_end_2d - origin_2d
        y_axis_2d = y_axis_2d / np.linalg.norm(y_axis_2d)
    else:
        y_axis_2d = np.array([1, 0])  # Default: right
    
    # Build info dict
    info = {
        # Position - convert to Python float
        'center_2d': [float(center_2d[0]), float(center_2d[1])],
        'center_3d': [float(position[0]), float(position[1]), float(position[2])],
        'distance_m': float(np.linalg.norm(position)),
        
        # Depth validation
        'depth_final': float(depth_estimate),
        'depth_sensor': float(depth_from_sensor) if depth_from_sensor is not None else None,
        'depth_geometry': float(depth_from_geometry),
        'depth_error_mm': float(depth_error * 1000),
        'depth_source': depth_source,  # 'sensor' or 'geometry'
        
        # Orientation
        'yaw_deg': float(euler[2]),
        'pitch_deg': float(euler[1]),
        'roll_deg': float(euler[0]),
        'euler_xyz_deg': [float(e) for e in euler],
        'quaternion_xyzw': [float(q) for q in quat],
        'rotation_vector': [float(r) for r in rvec.flatten()],
        
        # Axes
        'x_axis': [float(x) for x in x_axis],  # SHORT edge direction
        'y_axis': [float(y) for y in y_axis],  # LONG edge direction
        'z_axis': [float(z) for z in z_axis],  # Normal
        
        # Quality metrics
        'reprojection_error_px': float(mean_reprojection_error),
        'reprojection_errors_per_corner_px': [float(e) for e in reprojection_errors],
        'long_edge_px': float(width_px),
        'short_edge_px': float(height_px),
        'expected_aspect_ratio': float(real_width_m / real_height_m),
        'detected_aspect_ratio': float(width_px / height_px) if height_px > 0 else 0.0,
        'num_valid_depth_points': int(len(valid_depths)),
        
        # Raw data
        'corners_2d': [[float(c[0]), float(c[1])] for c in corners_2d],
        'corners_3d_projected': [[float(c[0]), float(c[1])] for c in projected_corners],
    }
    
    # Create visualizations if requested
    vis_images = None
    if return_visualization:
        vis_images = create_visualizations(
            rgb_image, mask, contour, corners_2d, 
            center_2d, x_axis_2d, y_axis_2d, 
            projected_corners, info
        )
    
    return T, info, vis_images


def create_visualizations(rgb_image, mask, contour, corners_2d, center_2d, 
                         x_axis_2d, y_axis_2d, projected_corners, info):
    """Create visualization images for Slack/debugging."""
    
    vis_images = {}
    
    # Convert RGB to BGR for OpenCV
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    
    # Image 1: Segmentation with corners
    vis_mask = bgr_image.copy()
    
    # # Green mask overlay
    # mask_overlay = np.zeros_like(vis_mask)
    # mask_overlay[mask > 0] = [0, 255, 0]
    # vis_mask = cv2.addWeighted(vis_mask, 0.6, mask_overlay, 0.4, 0)
    
    # ✅ Background stays at full brightness
    vis_mask = bgr_image.copy()

    # Only blend green over masked pixels
    mask_bool = mask > 0
    green = np.array([0, 220, 50], dtype=np.float32)

    vis_mask[mask_bool] = (
        bgr_image[mask_bool].astype(np.float32) * 0.55 +
        green * 0.45
    ).astype(np.uint8)

    # Draw contour (yellow)
    cv2.drawContours(vis_mask, [contour], -1, (0, 255, 255), 3)
    
    # Draw corners
    corner_colors = [(255, 0, 255), (0, 128, 255), (0, 255, 128), (255, 0, 128)]
    corner_names = ['TL', 'TR', 'BR', 'BL']

    for i, (corner, color, name) in enumerate(zip(corners_2d.astype(int), corner_colors, corner_names)):
        cx, cy = tuple(corner)

        # Outer black ring for contrast
        cv2.circle(vis_mask, (cx, cy), 18, (0, 0, 0), -1)
        # Colored filled circle
        cv2.circle(vis_mask, (cx, cy), 14, color, -1)
        # White inner dot
        cv2.circle(vis_mask, (cx, cy), 5, (255, 255, 255), -1)

        # Text offset per corner
        offsets = {'TL': (-45, -25), 'TR': (15, -25), 'BR': (15, 30), 'BL': (-45, 30)}
        ox, oy = offsets[name]
        tx, ty = cx + ox, cy + oy

        # Black shadow/outline for readability
        cv2.putText(vis_mask, name, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6)
        # Colored text on top
        cv2.putText(vis_mask, name, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
    
    # # Title
    # cv2.putText(vis_mask, "Segmentation", (20, 40),
    #            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 4)
    # cv2.putText(vis_mask, "Segmentation", (20, 40),
    #            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    
    vis_images['mask'] = vis_mask
    
    # Image 2: Pose with coordinate frame (paper quality)
    vis_pose = bgr_image.copy()

    def draw_text_outlined(img, text, pos, scale, color, thickness=2, outline_thickness=5):
        """Draw text with black outline for readability on any background."""
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), outline_thickness + thickness)
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)

    # Draw fitted bounding rectangle (white outline + colored line = clean contrast)
    cv2.polylines(vis_pose, [corners_2d.astype(int)], True, (0, 0, 0), 5)       # black outline
    cv2.polylines(vis_pose, [corners_2d.astype(int)], True, (255, 220, 0), 2)   # gold inner line

    # Reprojected corners — subtle, small ticks instead of noisy crosses
    for proj in projected_corners.astype(int):
        cv2.drawMarker(vis_pose, tuple(proj), (0, 0, 0), cv2.MARKER_CROSS, 16, 3)
        cv2.drawMarker(vis_pose, tuple(proj), (255, 0, 255), cv2.MARKER_CROSS, 14, 1)

    # Coordinate axes
    center = tuple(center_2d.astype(int))
    axis_len = 90

    # X-axis (RED)
    x_end = (int(center_2d[0] + axis_len * x_axis_2d[0]),
            int(center_2d[1] + axis_len * x_axis_2d[1]))
    cv2.arrowedLine(vis_pose, center, x_end, (0, 0, 0),   5, tipLength=0.25)   # outline
    cv2.arrowedLine(vis_pose, center, x_end, (0, 0, 220), 3, tipLength=0.25)   # red
    draw_text_outlined(vis_pose, 'X', (x_end[0]+8, x_end[1]+6), 1.1, (0, 0, 220))

    # Y-axis (GREEN)
    y_end = (int(center_2d[0] + axis_len * y_axis_2d[0]),
            int(center_2d[1] + axis_len * y_axis_2d[1]))
    cv2.arrowedLine(vis_pose, center, y_end, (0, 0, 0),   5, tipLength=0.25)   # outline
    cv2.arrowedLine(vis_pose, center, y_end, (0, 200, 0), 3, tipLength=0.25)   # green
    draw_text_outlined(vis_pose, 'Y', (y_end[0]+8, y_end[1]+6), 1.1, (0, 200, 0))

    # Z-axis (BLUE dot — pointing toward camera)
    cv2.circle(vis_pose, center, 14, (0, 0, 0),   -1)   # black outline ring
    cv2.circle(vis_pose, center, 11, (200, 80, 0), -1)  # filled blue
    cv2.circle(vis_pose, center,  5, (255, 255, 255), -1)  # white inner dot (Z "into screen" symbol)
    draw_text_outlined(vis_pose, 'Z', (center[0] + 16, center[1] - 14), 1.1, (200, 80, 0))

    # Info overlay
    y_offset = 30
    texts = [
        f"Dist: {info['distance_m']:.3f}m",
        f"Depth: {info['depth_final']:.3f}m ({info['depth_source']})",
        f"Yaw: {info['yaw_deg']:.1f}°",
        f"Reproj: {info['reprojection_error_px']:.2f}px",
    ]
    
    for text in texts:
        # cv2.putText(vis_pose, text, (10, y_offset),
        #            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
        # cv2.putText(vis_pose, text, (10, y_offset),
        #            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y_offset += 35
    
    vis_images['pose'] = vis_pose
    
    return vis_images


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'ok',
        'model_loaded': SAM3_MODEL is not None
    })


@app.route('/pose', methods=['POST'])
def get_pose():
    """
    Main pose estimation endpoint.
    
    Expected JSON:
    {
        "rgb": "base64_encoded_png_or_jpg",
        "depth": "base64_encoded_png_16bit",
        "camera_params": {
            "fx": 606.626,
            "fy": 605.549,
            "cx": 324.643,
            "cy": 247.317,
            "depth_scale": 0.001
        },
        "prompt": "rounded rectangle",  # optional
        "real_width_m": 0.104,          # optional (LONG edge)
        "real_height_m": 0.028,         # optional (SHORT edge)
        "return_images": true           # optional
    }
    
    Returns JSON:
    {
        "success": true,
        "T": [[...], [...], [...], [...]],  # 4x4 matrix
        "position": [x, y, z],
        "rotation_matrix": [[...], [...], [...]],
        "info": { ... },  # detailed metrics
        "images": {       # if return_images=true
            "mask": "base64...",
            "pose": "base64..."
        }
    }
    """
    try:
        data = request.get_json()
        
        # Decode RGB
        rgb_bytes = base64.b64decode(data['rgb'])
        rgb_array = np.frombuffer(rgb_bytes, dtype=np.uint8)
        rgb_image = cv2.imdecode(rgb_array, cv2.IMREAD_COLOR)
        rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
        
        # Decode depth
        depth_bytes = base64.b64decode(data['depth'])
        depth_array = np.frombuffer(depth_bytes, dtype=np.uint8)
        depth_image = cv2.imdecode(depth_array, cv2.IMREAD_UNCHANGED)
        
        camera_params = data['camera_params']
        prompt = data.get('prompt', 'rounded rectangle')
        real_width_m = data.get('real_width_m', 0.104)  # LONG
        real_height_m = data.get('real_height_m', 0.028)  # SHORT
        return_images = data.get('return_images', False)
        
        T, info, vis_images = estimate_pose(
            rgb_image, depth_image, camera_params, 
            prompt, real_width_m, real_height_m,
            return_visualization=return_images
        )
        
        response = {
            'success': True,
            'T': T.tolist(),
            'position': T[:3, 3].tolist(),
            'rotation_matrix': T[:3, :3].tolist(),
            'info': info
        }
        
        if return_images and vis_images is not None:
            images_b64 = {}
            for name, img in vis_images.items():
                _, encoded = cv2.imencode('.png', img)
                images_b64[name] = base64.b64encode(encoded.tobytes()).decode('utf-8')
            response['images'] = images_b64
        
        return jsonify(response)
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 400


if __name__ == '__main__':
    print("\n" + "="*70)
    print(" DECK POSE ESTIMATION SERVER")
    print("="*70)
    print(f"\nDeck feature: 104 mm x 28 mm recessed rounded rectangle")
    print(f"\nCoordinate Frame:")
    print(f"  X (RED):   SHORT edge (2.8 cm, vertical)")
    print(f"  Y (GREEN): LONG edge (10.4 cm, horizontal)")
    print(f"  Z (BLUE):  Normal (toward camera)")
    print(f"\nMethod: solvePnP (SOLVEPNP_IPPE)")
    print(f"\nInput: RGB + Depth images + camera params")
    print(f"Output: 4x4 pose matrix + quality metrics")
    print(f"\nServer: {HOST}:{PORT}")
    print("="*70 + "\n")
    
    init_sam3()
    app.run(host=HOST, port=PORT, debug=False)