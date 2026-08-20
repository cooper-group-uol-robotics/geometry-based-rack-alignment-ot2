"""
Target-slot edge extraction.

Unlike the rack edge, the slot edge moves through the image every time the
robot corrects itself, so it is re-detected on every frame. The detected
retaining spring anchors a region of interest, and the uppermost strong
horizontal boundary inside that region is fitted as the slot edge.

Its slope is compared with the rack edge slope to get the yaw error.

Known limitation: tall, high-contrast labware in the paired front-row slot
puts its own edges inside this region of interest and can corrupt the fit.
The workflow avoids this by loading each back-row slot before its paired
front-row slot.
"""

import cv2
import numpy as np

# Region of interest around the detected spring: this far above and below the
# spring box, and this far to its right, which is where the slot edge runs.
ROI_PAD_VERTICAL = 50
ROI_EXTEND_RIGHT = 600

# Sobel magnitudes above this percentile inside the region count as edges.
GRADIENT_PERCENTILE = 85

# Fewer ridge points than this means there is not enough evidence to fit.
MIN_RIDGE_POINTS = 50

RANSAC_MIN_SAMPLES = 30
RANSAC_RESIDUAL_PX = 2


def get_edge_line_debug(img_bgr, results,
                        crop_left=0, crop_top=0,
                        crop_right=0, crop_bottom=0,
                        pad_vertical=ROI_PAD_VERTICAL):
    """
    Fit the target-slot edge in the region anchored on the detected spring.

    img_bgr is the full camera frame and results is the YOLO result for the
    spring, whose box coordinates are relative to the cropped search region,
    so the crop offsets are added back here.

    Returns (info, debug) where info holds the fitted line in full-frame
    coordinates and debug holds the intermediate images. info["success"] is
    False whenever the edge could not be fitted.
    """
    debug = {}
    if img_bgr is None:
        return {"success": False}, debug

    H, W = img_bgr.shape[:2]
    debug["original"] = img_bgr.copy()

    if len(results.boxes) == 0:
        return {"success": False}, debug

    box = results.boxes.xyxy.cpu().numpy()[0].astype(int)

    # Spring box back into full-frame coordinates.
    x1 = box[0] + crop_left
    y1 = box[1] + crop_top
    x2 = box[2] + crop_left
    y2 = box[3] + crop_top

    roi_top = max(0, y1 - pad_vertical)
    roi_bot = min(H, y2 + pad_vertical)
    roi_left = max(0, x1)
    roi_right = min(W, x2 + ROI_EXTEND_RIGHT)

    if roi_right <= roi_left or roi_bot <= roi_top:
        return {"success": False}, debug

    roi = img_bgr[roi_top:roi_bot, roi_left:roi_right].copy()
    debug["roi"] = roi.copy()

    Hr, Wr = roi.shape[:2]

    # Blur then Sobel-Y, so the response follows horizontal structures.
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    debug["gray"] = gray
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    debug["blur"] = blur

    sobel_y = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.abs(sobel_y)
    mag_vis = cv2.convertScaleAbs(mag / (mag.max() + 1e-5) * 255)
    debug["sobel_mag"] = mag_vis
    debug["heatmap"] = cv2.applyColorMap(mag_vis, cv2.COLORMAP_JET)

    # Percentile threshold adapts to the contrast of the individual frame.
    thr = np.percentile(mag, GRADIENT_PERCENTILE)
    _, binary = cv2.threshold(mag, thr, 255, cv2.THRESH_BINARY)
    clean = binary.astype(np.uint8)

    # Opening drops isolated responses but keeps the long edge.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel)
    debug["clean"] = clean

    # Several horizontal responses can survive, so take the uppermost active
    # pixel per column: that is the top boundary of the slot.
    ridge_vis = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
    ridge_points = []
    for x in range(Wr):
        ys = np.where(clean[:, x] > 0)[0]
        if len(ys):
            y_top = ys[0]
            ridge_points.append((x, y_top))
            cv2.circle(ridge_vis, (x, y_top), 1, (0, 0, 255), -1)
    debug["ridge_points"] = ridge_vis

    if len(ridge_points) < MIN_RIDGE_POINTS:
        return {"success": False}, debug

    pts = np.array(ridge_points, np.float32)

    # RANSAC where available, least squares as a fallback.
    try:
        from sklearn.linear_model import RANSACRegressor
        ransac = RANSACRegressor(min_samples=RANSAC_MIN_SAMPLES,
                                 residual_threshold=RANSAC_RESIDUAL_PX)
        ransac.fit(pts[:, 0:1], pts[:, 1])
        m = float(ransac.estimator_.coef_[0])
        b = float(ransac.estimator_.intercept_)
    except Exception:
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
        m = float(vy / vx)
        b = float(y0 - m * x0)

    x_min, x_max = pts[:, 0].min(), pts[:, 0].max()
    p1 = (int(x_min), int(m * x_min + b))
    p2 = (int(x_max), int(m * x_max + b))

    # Back to full-frame coordinates. Translation does not change the slope,
    # so m is used directly as the slot orientation reference.
    p1g = (p1[0] + roi_left, p1[1] + roi_top)
    p2g = (p2[0] + roi_left, p2[1] + roi_top)

    debug["full_vis"] = img_bgr.copy()

    return {
        "success": True,
        "p1_global": p1g,
        "p2_global": p2g,
        "slope": m,
        "intercept": b,
        "roi_box": (roi_left, roi_top, roi_right, roi_bot),
    }, debug
