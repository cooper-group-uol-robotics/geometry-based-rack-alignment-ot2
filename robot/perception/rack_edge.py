"""
Rack lower-edge and reference-corner extraction.

Runs once per rack, while the robot holds it outside the OT-2 against the
uniform background board. The input image has already had its background
replaced with black by the segmentation server.

Steps: fixed crop to drop residual pixels at the mask boundary, Sobel-Y
threshold, pick the first row band with enough edge pixels, RANSAC a straight
line through that band, and take the leftmost inlier as the reference corner.

The corner is the rack-side reference point for translational alignment and
the fitted slope is the rack-side reference for the yaw correction. Both stay
valid for as long as the grasp holds, because the camera moves with the rack.
"""

import os

import cv2
import numpy as np

from config import (
    EDGE_BAND_HALF_HEIGHT,
    MIN_EDGE_POINTS,
    RANSAC_INLIER_PX,
    RANSAC_ITERATIONS,
    SOBEL_THRESHOLD,
)
from utils import notifications

# A row counts as the edge if it holds at least this fraction of the strongest
# row response. Relative rather than absolute so it copes with the contrast
# difference between a black tip rack and a transparent plate.
ROW_ENERGY_FRACTION = 0.3

DEBUG_IMAGE_PATH = os.environ.get("RACK_EDGE_DEBUG_PATH", "rack_edge_detection.png")


def fit_line_ransac(points, iters=RANSAC_ITERATIONS, thresh=RANSAC_INLIER_PX):
    """
    Fit y = mx + c to a point set, returning the model and its inliers.

    The inlier threshold also decides how far along the rounded corner the fit
    keeps collecting support, which is what makes the returned endpoint
    repeatable. Too small and the inlier set stops before the corner; too
    large and it wanders around the curve.
    """
    best_inliers = []
    best_model = None

    xs = points[:, 0]
    ys = points[:, 1]

    for _ in range(iters):
        i1, i2 = np.random.choice(len(points), 2, replace=False)
        x1, y1 = xs[i1], ys[i1]
        x2, y2 = xs[i2], ys[i2]

        if abs(x2 - x1) < 1e-3:
            continue

        m = (y2 - y1) / (x2 - x1)
        c = y1 - m * x1

        dist = np.abs(m * xs - ys + c) / np.sqrt(m * m + 1)
        inliers = np.where(dist < thresh)[0]

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_model = (m, c)

    if best_model is None:
        return None, np.array([])

    return best_model, points[best_inliers]


def detect_rack_bottom_edge_from_image(image_bgr,
                                       crop_top=0, crop_bottom=0,
                                       crop_left=0, crop_right=0,
                                       target_slot="slot 1",
                                       depth_frame=None,
                                       intrinsics=None,
                                       notify=True):
    """
    Extract the rack lower edge and reference corner from a segmented image.

    Returns (left_corner, right_point, (m, c), (x_fit, y_fit), corner,
    annotated_image), all in original image coordinates. Returns a tuple of
    None if there is not enough edge evidence to fit a line.

    depth_frame and intrinsics are optional and only used to print the corner
    position in camera coordinates, which helps when checking a new setup.
    """
    full_img = image_bgr.copy()
    H, W = full_img.shape[:2]

    # Crop to the region where the rack is expected to appear.
    img = full_img[crop_top:H - crop_bottom, crop_left:W - crop_right]
    Hc, Wc = img.shape[:2]

    # Sobel-Y responds to horizontal structures, including the lower edge.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel_abs = np.abs(sobel_y)
    edge_mask = sobel_abs > SOBEL_THRESHOLD

    row_energy = np.sum(edge_mask, axis=1)
    if row_energy.max() == 0:
        return None, None, None, None, None, None

    # The lower edge is the first sufficiently long horizontal structure
    # when scanning the crop from the top down.
    threshold = row_energy.max() * ROW_ENERGY_FRACTION
    significant_rows = np.where(row_energy > threshold)[0]
    if len(significant_rows) == 0:
        return None, None, None, None, None, None

    peak_row = significant_rows[0]

    # Search band around that row, allowing for the rack sitting slightly
    # higher or lower in the gripper.
    top = max(0, peak_row - EDGE_BAND_HALF_HEIGHT)
    bot = min(Hc, peak_row + EDGE_BAND_HALF_HEIGHT)

    band_mask = np.zeros_like(edge_mask)
    band_mask[top:bot, :] = edge_mask[top:bot, :]

    ys, xs = np.where(band_mask)
    points = np.column_stack([xs, ys]).astype(np.float32)
    print(f"[rack_edge] candidate edge points in band: {len(points)}")

    # Guard against fitting a line to a handful of noise pixels.
    if len(points) < MIN_EDGE_POINTS:
        return None, None, None, None, None, None

    # Fit the line.
    model = fit_line_ransac(points)
    if model[0] is None:
        return None, None, None, None, None, None

    (m, c), inliers = model

    # The physical corner is rounded, so the reference corner is the
    # leftmost point still consistent with the fitted line.
    xs_line = inliers[:, 0]
    x_left_crop = int(xs_line.min())
    y_left_crop = int(m * x_left_crop + c)

    # Extend the drawn line to the right edge of the original frame.
    x_right_original = W - 1
    x_right_crop = x_right_original - crop_left
    y_right_crop = int(m * x_right_crop + c)

    x_fit_crop = np.arange(x_left_crop, x_right_crop + 1)
    y_fit_crop = (m * x_fit_crop + c).astype(int)
    y_fit_crop = np.clip(y_fit_crop, 0, Hc - 1)

    # Map everything back from crop coordinates to the original frame.
    pL_full = (x_left_crop + crop_left, y_left_crop + crop_top)
    pR_full = (x_right_original, y_right_crop + crop_top)
    corner_full = pL_full

    if depth_frame is not None and intrinsics is not None:
        _report_corner_in_camera_frame(pL_full, depth_frame, intrinsics)

    x_fit_full = x_fit_crop + crop_left
    y_fit_full = y_fit_crop + crop_top
    line_points = (x_fit_full, y_fit_full)

    # Shifting the crop changes the intercept but not the slope.
    c_full = c + crop_top - m * crop_left
    line_params = (m, c_full)

    out = _annotate(full_img, x_fit_full, y_fit_full, pL_full, pR_full)
    cv2.imwrite(DEBUG_IMAGE_PATH, out)
    print(f"[rack_edge] corner at {pL_full}, saved {DEBUG_IMAGE_PATH}")

    if notify:
        notifications.send_image(
            DEBUG_IMAGE_PATH,
            title="Rack edge and corner",
            comment=f"Rack reference extracted. Moving to {target_slot}.",
        )

    return pL_full, pR_full, line_params, line_points, corner_full, out


def _report_corner_in_camera_frame(corner, depth_frame, intrinsics):
    """Print the corner in camera coordinates. Diagnostic only."""
    px, py = corner
    patch = 5
    depths = []
    for dy in range(-patch, patch + 1):
        for dx in range(-patch, patch + 1):
            d = depth_frame.get_distance(px + dx, py + dy)
            if d > 0:
                depths.append(d)

    if not depths:
        print(f"[rack_edge] no valid depth at corner pixel ({px}, {py})")
        return

    z_cam = float(np.median(depths))
    x_cam = (px - intrinsics.ppx) * z_cam / intrinsics.fx
    y_cam = (py - intrinsics.ppy) * z_cam / intrinsics.fy
    print(f"[rack_edge] corner in camera frame: "
          f"X={x_cam:.4f} Y={y_cam:.4f} Z={z_cam:.4f} m")


def _annotate(image, x_fit, y_fit, left_corner, right_point):
    """Draw the fitted edge and the reference corner for logging."""
    out = image.copy()

    pts = np.vstack([x_fit, y_fit]).T.astype(np.int32)
    cv2.polylines(out, [pts], False, (255, 255, 0), 5)

    cv2.circle(out, left_corner, 20, (0, 0, 255), -1)
    cv2.circle(out, left_corner, 20, (0, 255, 255), 4)
    cv2.circle(out, right_point, 10, (0, 255, 0), -1)

    text_y = left_corner[1] - 30 if left_corner[1] > 50 else left_corner[1] + 50
    cv2.putText(out, f"corner {left_corner}",
                (left_corner[0] + 30, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    return out
