"""
Per-frame alignment logging.

Every correction step writes the frame as a PNG and the measurements beside
it as a plain text file. Useful for working out after the fact why a
particular placement did not converge.
"""


def save_alignment_metadata(
    path,
    spring_center, rack_point, corner,
    rack_line_m, rack_line_c,
    distance, angle_center,
    dx_action, dy_action,
    vertical_diff, horizontal_diff,
    spring_crop, stage_type,
    line_info, line_angle
):
    """Writes alignment + vision metadata into .txt log file."""
    
    with open(path, "w") as f:
        # Basic alignment info
        f.write(f"spring_center: {spring_center}\n")
        f.write(f"rack_point: {rack_point}\n")
        f.write(f"corner: {corner}\n")
        f.write(f"rack_line_m: {rack_line_m}\n")
        f.write(f"rack_line_c: {rack_line_c}\n")
        f.write(f"distance: {distance}\n")
        f.write(f"angle_center: {angle_center}\n")
        f.write(f"dx_action: {dx_action}\n")
        f.write(f"dy_action: {dy_action}\n")
        f.write(f"vertical_diff: {vertical_diff}\n")
        f.write(f"horizontal_diff: {horizontal_diff}\n")
        f.write(f"spring_crop: {spring_crop}\n")
        f.write(f"stage_type: {stage_type}\n")

        # Slot line metadata section
        if line_info is not None and line_info.get("success", False):
            f.write("\n# ---- Spring Slot Line ----\n")
            f.write(f"slot_p1_global: {line_info['p1_global']}\n")
            f.write(f"slot_p2_global: {line_info['p2_global']}\n")
            f.write(f"slot_slope: {line_info['slope']}\n")
            f.write(f"slot_intercept: {line_info['intercept']}\n")
            f.write(f"slot_roi_box: {line_info['roi_box']}\n")
            f.write(f"line_angle: {line_angle}\n")
        else:
            f.write("\n# ---- Spring Slot Line NOT detected ----\n")
            f.write("slot_p1_global: None\n")
            f.write("slot_p2_global: None\n")
            f.write("slot_slope: None\n")
            f.write("slot_intercept: None\n")
            f.write("slot_roi_box: None\n")
            f.write(f"line_angle: {line_angle}\n")
