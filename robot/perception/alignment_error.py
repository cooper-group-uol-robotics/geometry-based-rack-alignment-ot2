"""
Alignment error estimation.

Brings together the two slot-side measurements and turns them into the
correction the controller should apply:

  - the retaining spring, detected with a single-class YOLOv9c-seg model,
    gives the slot-side reference point;
  - the target-slot edge, fitted in slot_edge.py, gives the slot-side
    orientation reference.

The translational error is the image displacement between the stored rack
corner and the spring centre, compared against a target window. The rack and
the spring are different physical features, so the target is a non-zero
offset measured from correctly seated racks rather than zero.

The yaw error is the signed angle between the rack edge and the slot edge.

Two stages share this code. The coarse stage works at roughly 100 mm above
the slot with a cropped search region, the fine stage at roughly 10 mm with
the full frame. They differ only in the target windows and the crop.
"""

import math

import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    ANGLE_TOLERANCE_DEG,
    COARSE_HORIZONTAL_WINDOW_PX,
    COARSE_VERTICAL_WINDOW_PX,
    FINE_HORIZONTAL_WINDOW_PX,
    FINE_VERTICAL_WINDOW_PX,
    SPRING_CONF_THRESHOLD,
    SPRING_MODEL_PATH,
)
from perception.slot_edge import get_edge_line_debug

# Target windows per stage, as (vertical, horizontal) pixel intervals.
STAGE_WINDOWS = {
    "stage1": (COARSE_VERTICAL_WINDOW_PX, COARSE_HORIZONTAL_WINDOW_PX),
    "stage2": (FINE_VERTICAL_WINDOW_PX, FINE_HORIZONTAL_WINDOW_PX),
}

print(f"[alignment] loading spring model from {SPRING_MODEL_PATH}")
model = YOLO(SPRING_MODEL_PATH)


def signed_angle(m1, m2):
    """Angle of the second line relative to the first, in degrees."""
    return math.degrees(math.atan((m2 - m1) / (1 + m1 * m2)))


def analyze_rack_alignment_stage(
        rgb_image,
        rack_point,
        rack_line=None,
        threshold_type="stage1",
        top_spring=0, bottom_spring=0,
        left_spring=0, right_spring=0,
        save_debug=False, save_path=None,
        ANGLE_TOL=ANGLE_TOLERANCE_DEG):
    """
    Measure the residual alignment error for one camera frame.

    rack_point is the stored rack reference corner and rack_line is
    (m, c, x_fit, y_fit) for the fitted rack edge. The spring is searched for
    inside the frame minus the given margins.

    Returns a tuple of (distance, angle, status, dx_action, dy_action,
    vertical_diff, horizontal_diff, spring_center, line_angle, line_info,
    spring_crop, stage_type). The actions are the strings the controller
    turns into motion; "No Move" on both plus an in-tolerance line_angle
    means the stage is complete.

    If the spring is not found the return asks for a downward move, which
    brings the spring back into view from behind the held rack.
    """
    if threshold_type not in STAGE_WINDOWS:
        raise ValueError("threshold_type must be 'stage1' or 'stage2'")

    H, W = rgb_image.shape[:2]
    debug = rgb_image.copy()

    cv2.circle(debug, rack_point, 12, (255, 0, 0), -1)

    # Show the region the spring is searched in.
    crop_x1 = left_spring
    crop_y1 = top_spring
    crop_x2 = W - right_spring
    crop_y2 = H - bottom_spring
    cv2.rectangle(debug, (crop_x1, crop_y1), (crop_x2, crop_y2), (0, 0, 255), 3)
    cv2.putText(debug, "Spring search area", (crop_x2 - 300, crop_y1 + 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    # Rack edge, extracted once before entering the OT-2.
    rack_slope = None
    if rack_line is not None:
        m, c, x_fit, y_fit = rack_line
        rack_slope = m
        if x_fit is not None and y_fit is not None:
            pts = np.vstack([x_fit, y_fit]).T.astype(np.int32)
            cv2.polylines(debug, [pts], False, (0, 255, 0), 3)

    # Spring detection.
    spring_crop = rgb_image[top_spring:H - bottom_spring,
                            left_spring:W - right_spring]
    if spring_crop.size == 0:
        print("[alignment] invalid spring crop, falling back to full frame")
        spring_crop = rgb_image.copy()
        top_spring = left_spring = 0

    results = model.predict(spring_crop, verbose=False)
    result = results[0]

    spring_center = None
    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        idx = np.argmax(confs)
        if confs[idx] >= SPRING_CONF_THRESHOLD:
            x1, y1, x2, y2 = boxes[idx].astype(int)
            x1 += left_spring
            x2 += left_spring
            y1 += top_spring
            y2 += top_spring

            # The model predicts a mask, but the controller uses the centre of
            # the axis-aligned box around it.
            spring_center = ((x1 + x2) // 2, (y1 + y2) // 2)
            cv2.circle(debug, spring_center, 12, (255, 0, 0), -1)
        else:
            print("[alignment] spring detected but confidence below threshold")

    if spring_center is None:
        print("[alignment] spring not found, requesting downward move")
        if save_debug and save_path:
            cv2.imwrite(save_path, debug)
        return (None, None, "No Spring", "No Move", "Move Down",
                None, None, None, None, None,
                (top_spring, bottom_spring, left_spring, right_spring),
                threshold_type)

    # Slot edge, anchored on the spring detection.
    spring_line_slope = None
    spring_line_points = None

    line_info, _ = get_edge_line_debug(rgb_image, result,
                                       left_spring, top_spring,
                                       right_spring, bottom_spring)

    if line_info["success"]:
        spring_line_slope = line_info["slope"]
        spring_line_points = (line_info["p1_global"], line_info["p2_global"])

        roi_left, roi_top, roi_right, roi_bot = line_info["roi_box"]
        cv2.rectangle(debug, (roi_left, roi_top), (roi_right, roi_bot),
                      (255, 0, 0), 4)
        cv2.putText(debug, "ROI", (roi_left, max(roi_top - 5, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
    else:
        print("[alignment] slot edge not detected")

    # Displacement from the rack corner to the spring centre. The vertical
    # sign is flipped because image rows increase downwards, so both
    # components follow the robot's calibrated correction directions.
    horizontal = spring_center[0] - rack_point[0]
    vertical = rack_point[1] - spring_center[1]

    distance = float(np.hypot(horizontal, vertical))
    angle = float(np.degrees(np.arctan2(horizontal, vertical)))

    (vertical_low, vertical_high), (horizontal_low, horizontal_high) = \
        STAGE_WINDOWS[threshold_type]

    vertical_mid = (vertical_low + vertical_high) / 2.0
    horizontal_mid = (horizontal_low + horizontal_high) / 2.0
    vertical_diff = vertical - vertical_mid
    horizontal_diff = horizontal - horizontal_mid

    dx_action = "No Move"
    dy_action = "No Move"

    if vertical < vertical_low:
        dy_action = "Move Down"
    elif vertical > vertical_high:
        dy_action = "Move Up"

    if horizontal < horizontal_low:
        dx_action = "Move Left"
    elif horizontal > horizontal_high:
        dx_action = "Move Right"

    status = "safe" if (dx_action == "No Move" and dy_action == "No Move") \
        else "Correction Needed"

    cv2.line(debug, rack_point, spring_center, (255, 255, 255), 3)
    cv2.putText(debug, f"angle={angle:.1f} deg  dist={distance:.1f}px",
                (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    cv2.putText(debug, f"vertical={vertical:.1f}px  horizontal={horizontal:.1f}px",
                (50, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

    move_color = (0, 255, 0) if status == "safe" else (0, 0, 255)
    cv2.putText(debug, f"Translation: dx={dx_action}, dy={dy_action}",
                (50, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.0, move_color, 2)

    # Yaw error between the two fitted edges.
    line_angle = None
    if (rack_slope is not None) and (spring_line_slope is not None):
        line_angle = signed_angle(rack_slope, spring_line_slope)

        if abs(line_angle) <= ANGLE_TOL:
            rot_action = "No Rotate"
        elif line_angle > ANGLE_TOL:
            rot_action = "Rotate Clockwise"
        else:
            rot_action = "Rotate Counter Clockwise"

        angle_ok = (rot_action == "No Rotate")
        angle_color = (0, 255, 0) if angle_ok else (0, 0, 255)

        if spring_line_points is not None:
            p1g, p2g = spring_line_points
            cv2.line(debug, p1g, p2g, angle_color, 3)

        cv2.putText(debug, f"Rotation angle={line_angle:.2f} deg",
                    (50, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        cv2.putText(debug, f"Rotation: {rot_action}",
                    (50, 280), cv2.FONT_HERSHEY_SIMPLEX, 1.0, angle_color, 2)

    if save_debug and save_path:
        cv2.imwrite(save_path, debug)

    return (distance, angle, status, dx_action, dy_action,
            vertical_diff, horizontal_diff, spring_center,
            line_angle, line_info,
            (top_spring, bottom_spring, left_spring, right_spring),
            threshold_type)
