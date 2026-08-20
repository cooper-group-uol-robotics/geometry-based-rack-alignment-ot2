"""
Rack lower-edge and corner extraction straight from image gradients.

This is the first method that was tried, before the segmentation-assisted one
in rack_edge.py. It needs no model and no server, only OpenCV, so it is worth
having when a GPU is not available or when you want to see what the geometry
alone can do.

It works on the raw frame, which is also its weakness. Strong shadows,
reflections, background structure and transparent rack walls all produce
gradient responses of their own, and any of them can move the detected edge
row or the corner column. That is why the alignment experiments use the
segmented method instead. Both return the same tuple, so they are drop-in
replacements for each other.

How it works. The rack sits against a plain background, so scanning down the
image there is one row band where the horizontal gradient is strongest: the
rack's lower edge. Within that band the strongest response per column traces
the edge. Reading along that trace from the background side, the response
jumps up where the rack starts, and that step is the corner.
"""

import cv2
import numpy as np

# Row-energy profile smoothing, and the central region searched for its peak.
# The margins are skipped so image borders cannot win.
ROW_SMOOTH = 51
SEARCH_TOP = 0.10
SEARCH_BOTTOM = 0.90

# Half height of the band kept around the peak row.
BAND_HALF = 30

# Smoothing applied to the per-column ridge and to the strength profile.
RIDGE_SMOOTH = 15
STRENGTH_SMOOTH = 51

# The step is only accepted if the response stays above threshold across this
# many following columns, which rejects single bright scratches or specks.
CONFIRM_WINDOW = 40

# Fractions of the width used as background and rack reference regions.
BACKGROUND_FRACTION = 0.25
RACK_FRACTION = 0.25


def extract_ridge(img_bgr):
    """
    Trace the rack's lower edge across the image.

    Returns the gradient magnitude, the row-energy profile, the peak row, the
    band around it, the ridge as (x, y) points, and the response strength per
    column.
    """
    H, W = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    # The full magnitude is only for display; the vertical part does the work.
    magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)

    # Mean vertical-gradient response per row, smoothed so a single noisy row
    # cannot become the peak.
    row_energy = np.abs(sobel_y).mean(axis=1)
    row_energy = cv2.GaussianBlur(row_energy[:, None], (1, ROW_SMOOTH), 0)[:, 0]

    y0, y1 = int(H * SEARCH_TOP), int(H * SEARCH_BOTTOM)
    peak = y0 + int(np.argmax(row_energy[y0:y1]))
    top, bottom = max(0, peak - BAND_HALF), min(H, peak + BAND_HALF)

    # Strongest response per column inside the band, and how strong it was.
    band = np.abs(sobel_y)[top:bottom, :]
    ys_raw = np.argmax(band, axis=0)
    strengths = band[ys_raw, np.arange(W)].astype(np.float32)

    ys = (ys_raw + top).astype(np.float32)
    ys_smooth = cv2.GaussianBlur(ys[:, None], (1, RIDGE_SMOOTH), 0).flatten()
    ridge = np.vstack([np.arange(W), ys_smooth]).T

    return dict(magnitude=magnitude, row_energy=row_energy, peak=peak,
                top=top, bottom=bottom, ridge=ridge, strengths=strengths)


def find_step(strengths,
              background_fraction=BACKGROUND_FRACTION,
              rack_fraction=RACK_FRACTION):
    """
    Find the column where the edge response steps up from background to rack.

    The threshold is halfway between the median response over the background
    side and the median over the rack side, so it adapts to each image rather
    than being fixed. Returns the step column plus everything needed to plot
    how it was chosen.
    """
    N = len(strengths)
    s = cv2.GaussianBlur(strengths[:, None], (1, STRENGTH_SMOOTH), 0)[:, 0]

    left_end = max(int(N * background_fraction), 10)
    right_start = min(int(N * (1.0 - rack_fraction)), N - 10)
    low = float(np.median(s[:left_end]))
    high = float(np.median(s[right_start:]))
    threshold = 0.5 * (low + high)

    step_x = None
    for x in range(N - CONFIRM_WINDOW):
        if s[x] > threshold and np.mean(s[x:x + CONFIRM_WINDOW]) > threshold:
            step_x = x
            break

    if step_x is None:
        # Nothing cleared the threshold convincingly, so fall back to the
        # steepest rise in the smoothed profile.
        step_x = int(np.argmax(np.diff(s)))

    return dict(step_x=step_x, smoothed=s, low=low, high=high,
                threshold=threshold, left_end=left_end, right_start=right_start)


def detect_rack_bottom_edge_gradient(image_bgr,
                                     crop_top=0, crop_bottom=0,
                                     crop_left=0, crop_right=0,
                                     target_slot="slot 1",
                                     annotate=True):
    """
    Extract the rack lower edge and reference corner without segmentation.

    Returns the same tuple as the segmented version in rack_edge.py:
    (left_corner, right_point, (m, c), (x_fit, y_fit), corner, annotated),
    all in original image coordinates, so the two can be swapped freely.

    The line here is a least-squares fit through the ridge from the corner
    rightwards, rather than a RANSAC fit, because the ridge is already one
    point per column.
    """
    full = image_bgr.copy()
    H, W = full.shape[:2]

    img = full[crop_top:H - crop_bottom, crop_left:W - crop_right]
    if img.size == 0:
        return None, None, None, None, None, None

    d = extract_ridge(img)
    step = find_step(d["strengths"])

    ridge = d["ridge"]
    step_x = step["step_x"]

    idx = int(np.argmin(np.abs(ridge[:, 0] - step_x)))
    corner_x, corner_y = ridge[idx]

    # Fit the edge over the rack side only, from the corner rightwards.
    right = ridge[idx:]
    if len(right) < 2:
        return None, None, None, None, None, None
    m, c = np.polyfit(right[:, 0], right[:, 1], 1)

    pL = (int(round(corner_x)) + crop_left, int(round(corner_y)) + crop_top)
    x_right = W - 1 - crop_left
    pR = (W - 1, int(round(m * x_right + c)) + crop_top)

    x_fit = np.arange(int(round(corner_x)), x_right + 1)
    y_fit = np.clip((m * x_fit + c).astype(int), 0, img.shape[0] - 1)

    # Shifting the crop moves the intercept but not the slope.
    line_params = (float(m), float(c + crop_top - m * crop_left))
    line_points = (x_fit + crop_left, y_fit + crop_top)

    out = None
    if annotate:
        out = _annotate(full, line_points[0], line_points[1], pL, pR)

    print(f"[rack_edge_gradient] peak row {d['peak'] + crop_top}, "
          f"threshold {step['threshold']:.1f}, corner {pL}")

    return pL, pR, line_params, line_points, pL, out


def _annotate(image, x_fit, y_fit, left_corner, right_point):
    """Draw the traced edge and the detected corner."""
    out = image.copy()
    pts = np.vstack([x_fit, y_fit]).T.astype(np.int32)
    cv2.polylines(out, [pts], False, (255, 255, 0), 5)
    cv2.circle(out, left_corner, 20, (0, 0, 255), -1)
    cv2.circle(out, left_corner, 20, (0, 255, 255), 4)
    cv2.circle(out, right_point, 10, (0, 255, 0), -1)
    text_y = left_corner[1] - 30 if left_corner[1] > 50 else left_corner[1] + 50
    cv2.putText(out, f"corner {left_corner}", (left_corner[0] + 30, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return out
