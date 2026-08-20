"""
Two-stage coarse-to-fine alignment and insertion.

The rack reference is extracted once, outside the OT-2, against the uniform
background board. Because the camera is on the wrist and moves with the rack,
that reference stays valid for the whole placement as long as the grasp holds.

Inside the OT-2 the robot then runs two correction passes:

  Stage 1, roughly 100 mm above the slot. Enough clearance to move freely.
           Corrects translation and yaw with larger steps at a fixed height.
  Stage 2, roughly 10 mm above the slot, still out of contact. The shorter
           camera distance increases the image scale, so smaller residual
           errors can be resolved. Same corrections, smaller steps and
           tighter target windows.

Insertion only happens once both the translation and the yaw conditions are
met at stage 2. If stage 2 runs out of attempts the rack is placed
best-effort and the function returns False, so the caller can record the
placement as unverified rather than as a success.
"""

import os
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import panda_py
import pyrealsense2 as rs
import requests
from panda_py import libfranka
from scipy.spatial.transform import Rotation as R

from config import (
    ANGLE_TOLERANCE_DEG,
    COARSE_SPRING_CROP,
    FINE_SPRING_CROP,
    FRANKA_HOSTNAME,
    LARGE_STEP_THRESHOLD_PX,
    LOG_DIR,
    MAX_ALIGNMENT_ATTEMPTS,
    RACK_CROP_BOTTOM, RACK_CROP_LEFT, RACK_CROP_RIGHT, RACK_CROP_TOP,
    ROTATION_STEP_DEG,
    SEGMENTATION_URL,
    STEP_LARGE_M, STEP_SMALL_M,
    VIDEO_DIR,
    Z_APPROACH_M, Z_FINE_M,
)
from perception.alignment_error import analyze_rack_alignment_stage
from perception.rack_edge import detect_rack_bottom_edge_from_image
from utils import notifications
from utils.alignment_log import save_alignment_metadata

# Cartesian impedance used for the corrective moves. Softened for large steps
# and stiffened for fine ones, so the arm stays compliant when it is moving
# further but holds position accurately near convergence.
BASE_STIFFNESS = np.array([600, 600, 600, 400, 250, 150, 50])
LARGE_STEP_THRESHOLD_M = 0.002

# Gripper opening used to release a rack.
RELEASE_WIDTH_M = 0.0555

# How far the rack is pushed down into the slot once alignment is confirmed,
# how far it goes down when alignment never converged, and how far the arm
# retracts afterwards.
INSERT_DEPTH_M = 0.01
UNCONFIRMED_INSERT_DEPTH_M = 0.02
RETRACT_HEIGHT_M = 0.11

# Orientation the gripper is held at while aligning. Very slightly off
# vertical, which matches the calibrated approach for this cell.
ALIGN_ROLL_DEG = 179.5
ALIGN_PITCH_DEG = -1.0

# Joint waypoints from the edge-detection pose into the OT-2. These belong to
# this robot and OT-2 arrangement and need re-teaching for another cell.
Q_APPROACH_1 = [1.1573791367296586, -0.39041802567348144, -0.3089278575743438,
                -2.390232745823565, -0.13645343869924545, 2.0402820063167146,
                0.728103888279034]
Q_APPROACH_2 = [0.6679027054010853, -0.4075959401363569, -0.4947976241591466,
                -2.432653851492363, -0.20401544687805248, 2.1035049979482388,
                1.1073912424312695]
Q_INSIDE_OT2 = [0.37192881217326546, -0.030705216997402734, -0.2716641324818431,
                -2.0949646771315544, -0.034720237692213815, 2.0847736915482415,
                0.9078737968661719]

DEBUG_IMAGE_PATH = "alignment_corrections.png"


def send_image_to_segmentation(image_bgr, server_url=SEGMENTATION_URL):
    """
    Ask the vision PC to replace the background with black.

    Returns the segmented image, or None if the server could not be reached,
    in which case the caller falls back to the raw frame.
    """
    import base64
    import io

    from PIL import Image

    try:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        buffered = io.BytesIO()
        Image.fromarray(image_rgb).save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        response = requests.post(f"{server_url}/process_image",
                                 json={"image": img_base64}, timeout=30)
        if response.status_code != 200:
            return None

        result = response.json()
        if not result["success"]:
            return None

        result_bytes = base64.b64decode(result["image"])
        result_rgb = np.array(Image.open(io.BytesIO(result_bytes)))
        return cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)

    except Exception as exc:
        print(f"[segmentation] request failed: {exc}")
        return None


def _rotation_step(line_angle, tolerance=ANGLE_TOLERANCE_DEG):
    """
    Yaw correction for the measured edge-to-edge angle.

    Image rows increase downwards, so a positive angle means the slot edge sits
    clockwise of the rack edge and the correction is negative. Inside the
    tolerance no rotation is requested, which stops the controller chasing
    small variations in the fitted slopes.
    """
    if line_angle is None:
        return 0.0
    if line_angle > tolerance:
        return -ROTATION_STEP_DEG
    if line_angle < -tolerance:
        return ROTATION_STEP_DEG
    return 0.0


def _apply_correction(panda, dx, dy, dtheta, z_hold, stiffness, speed):
    """
    Apply one in-plane correction while holding the height fixed.

    dy moves along the robot's x axis and dx along its y axis, which is how
    the camera frame maps onto the base frame for this mounting.
    """
    pose = panda.get_pose()
    pose[0, 3] += dy
    pose[1, 3] += dx
    pose[2, 3] = z_hold

    yaw_now = R.from_matrix(pose[:3, :3]).as_euler("xyz", degrees=True)[2]
    pose[:3, :3] = R.from_euler(
        "xyz", [ALIGN_ROLL_DEG, ALIGN_PITCH_DEG, yaw_now + dtheta],
        degrees=True).as_matrix()

    panda.move_to_pose(pose, speed_factor=speed, stiffness=stiffness)
    panda.recover()


def _release_and_retract(panda, pipeline, target_slot, aligned, attempts):
    """Push the rack down, open the gripper and lift clear of the deck."""
    panda.recover()
    pose = panda.get_pose()

    if aligned:
        # Confirmed alignment: a short shove seats the rack. This move keeps
        # the driver's default impedance rather than the softened one used
        # while correcting, so the rack is actually pushed home.
        pose[2, 3] -= INSERT_DEPTH_M
        panda.move_to_pose(pose, speed_factor=0.04)
    else:
        # Alignment never converged. Go down further but stay compliant, so
        # a rack that catches on the guide lip does not get forced.
        pose[2, 3] -= UNCONFIRMED_INSERT_DEPTH_M
        panda.move_to_pose(pose, speed_factor=0.01, stiffness=0.8 * BASE_STIFFNESS)

    panda.recover()
    time.sleep(0.3)

    gripper = libfranka.Gripper(FRANKA_HOSTNAME)
    gripper.move(RELEASE_WIDTH_M, 0.1 if aligned else 0.2)
    time.sleep(1.5)

    pose[2, 3] += RETRACT_HEIGHT_M
    panda.move_to_pose(pose, speed_factor=0.05 if aligned else 0.02,
                       stiffness=BASE_STIFFNESS)
    panda.recover()

    try:
        frames = pipeline.wait_for_frames()
        final_image = np.asanyarray(frames.get_color_frame().get_data())
        if aligned:
            comment = (f"Rack inserted into {target_slot}. "
                       f"Alignment confirmed after {attempts} stage 2 attempts.")
        else:
            comment = (f"Rack released into {target_slot} without confirmed "
                       f"alignment. Needs checking.")
        notifications.send_image(final_image,
                                 title=f"Placement - {target_slot}",
                                 comment=comment)
    except Exception as exc:
        print(f"[notify] could not capture the final frame: {exc}")


def place_rack_with_alignment(panda, gripper, slot_pose, pipeline, target_slot,
                              save_video=True, video_dir=VIDEO_DIR):
    """
    Align a held rack over its target slot and insert it.

    slot_pose is the slot pose in the robot base frame, from
    slot_localisation. Returns True if alignment was confirmed before
    insertion and False if stage 2 ran out of attempts and the rack was
    placed best-effort.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(LOG_DIR, timestamp)
    os.makedirs(log_dir, exist_ok=True)
    frame_id = 0

    video_writer = None
    video_path = None
    stop_recording = threading.Event()
    record_thread = None

    if save_video:
        os.makedirs(video_dir, exist_ok=True)
        video_path = os.path.join(video_dir, f"5_placement_{timestamp}.avi")
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        video_writer = cv2.VideoWriter(video_path, fourcc, 30.0, (1920, 1080))
        print(f"[video] recording {video_path}")

        def record_continuously():
            while not stop_recording.is_set():
                try:
                    frames = pipeline.wait_for_frames()
                    color_frame = frames.get_color_frame()
                    if color_frame and video_writer is not None:
                        video_writer.write(np.asanyarray(color_frame.get_data()))
                except Exception:
                    pass

        record_thread = threading.Thread(target=record_continuously)
        record_thread.start()

    try:
        # Rack reference, extracted once while the rack is still outside the
        # OT-2 in front of the background board.
        align = rs.align(rs.stream.color)
        frames = align.process(pipeline.wait_for_frames())
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("No frame available for rack edge extraction")

        color_image = np.asanyarray(color_frame.get_data())
        intrinsics = color_frame.profile.as_video_stream_profile().intrinsics

        frame_prefix = os.path.join(log_dir, f"frame_{frame_id:04d}")
        cv2.imwrite(frame_prefix + ".png", color_image)

        notifications.send_image(
            color_image,
            comment="Rack grasped. Extracting the rack edge and corner.")

        processed_image = send_image_to_segmentation(color_image)
        if processed_image is None:
            print("[segmentation] unavailable, falling back to the raw frame")
            processed_image = color_image

        pL, pR, line_params, line_points, corner, _ = \
            detect_rack_bottom_edge_from_image(
                processed_image,
                crop_top=RACK_CROP_TOP,
                crop_bottom=RACK_CROP_BOTTOM,
                crop_left=RACK_CROP_LEFT,
                crop_right=RACK_CROP_RIGHT,
                target_slot=target_slot,
                depth_frame=depth_frame,
                intrinsics=intrinsics,
            )

        if line_params is None:
            raise RuntimeError("Rack edge extraction failed, cannot align")

        m, c = line_params
        x_line, y_line = line_points
        rack_line = (m, c, x_line, y_line)
        rack_point = pL

        print(f"[align] rack corner {pL}, edge slope {m:.5f}")

        save_alignment_metadata(
            path=frame_prefix + ".txt",
            spring_center=None, rack_point=rack_point, corner=corner,
            rack_line_m=m, rack_line_c=c,
            distance=None, angle_center=None,
            dx_action=None, dy_action=None,
            vertical_diff=None, horizontal_diff=None,
            spring_crop=None, stage_type=None,
            line_info=None, line_angle=None)

        # Carry the rack into the OT-2 and up to the target slot.
        speed_factor = 0.05
        for q in (Q_APPROACH_1, Q_APPROACH_2, Q_INSIDE_OT2):
            panda.move_to_joint_position(q, speed_factor=speed_factor)

        slot_pose[2, 3] = Z_APPROACH_M
        q_current = np.array(panda.get_state().q, float)
        q_above_slot = solve_ik(slot_pose, q_current)
        panda.move_to_joint_position(q_above_slot, speed_factor=0.02)
        print(f"[align] holding above {target_slot}")

        z_stage1 = panda.get_pose().copy()[2, 3]

        # Stage 1 restarts rather than giving up: a failed cycle usually means
        # the spring was temporarily hidden behind the rack, and the fallback
        # downward move brings it back into view.
        stage1_cycle = 0
        while True:
            stage1_cycle += 1
            print(f"[align] stage 1, cycle {stage1_cycle}")

            for attempt in range(1, MAX_ALIGNMENT_ATTEMPTS + 30):
                frames = pipeline.wait_for_frames()
                rgb_image = np.asanyarray(frames.get_color_frame().get_data())

                (distance, angle, status, dx_action, dy_action,
                 vertical_diff, horizontal_diff, spring_center,
                 line_angle, line_info, spring_crop, stage_type) = \
                    analyze_rack_alignment_stage(
                        rgb_image=rgb_image,
                        rack_point=rack_point,
                        rack_line=rack_line,
                        threshold_type="stage1",
                        top_spring=COARSE_SPRING_CROP["top"],
                        bottom_spring=COARSE_SPRING_CROP["bottom"],
                        left_spring=COARSE_SPRING_CROP["left"],
                        right_spring=COARSE_SPRING_CROP["right"],
                        save_debug=True, save_path=DEBUG_IMAGE_PATH,
                        ANGLE_TOL=ANGLE_TOLERANCE_DEG)

                frame_id += 1
                frame_prefix = os.path.join(log_dir, f"frame_{frame_id:04d}")
                cv2.imwrite(frame_prefix + ".png", rgb_image)
                save_alignment_metadata(
                    path=frame_prefix + ".txt",
                    spring_center=spring_center, rack_point=rack_point,
                    corner=corner, rack_line_m=m, rack_line_c=c,
                    distance=distance, angle_center=angle,
                    dx_action=dx_action, dy_action=dy_action,
                    vertical_diff=vertical_diff, horizontal_diff=horizontal_diff,
                    spring_crop=spring_crop, stage_type=stage_type,
                    line_info=line_info, line_angle=line_angle)

                if spring_center is None or distance is None:
                    # Nothing to measure against: move down, which usually
                    # reveals the spring from behind the held rack.
                    dx_action = "No Move"
                    dy_action = "Move Down"
                    horizontal_diff = 0
                    vertical_diff = 0

                dx_step = (STEP_LARGE_M if abs(horizontal_diff) > LARGE_STEP_THRESHOLD_PX
                           else STEP_SMALL_M)
                dy_step = (STEP_LARGE_M if abs(vertical_diff) > LARGE_STEP_THRESHOLD_PX
                           else STEP_SMALL_M)

                dx = (-dx_step if dx_action == "Move Left"
                      else dx_step if dx_action == "Move Right" else 0)
                dy = (-dy_step if dy_action == "Move Up"
                      else dy_step if dy_action == "Move Down" else 0)
                dtheta = _rotation_step(line_angle)

                print(f"[stage1] cycle={stage1_cycle} attempt={attempt} "
                      f"dx={dx:.4f} dy={dy:.4f} dtheta={dtheta:.2f}")

                stage1_done = (dx_action == "No Move" and dy_action == "No Move"
                               and line_angle is not None
                               and abs(line_angle) <= ANGLE_TOLERANCE_DEG)

                if stage1_done:
                    print("[align] stage 1 complete, descending to stage 2")
                    pose = panda.get_pose()
                    pose[2, 3] = Z_FINE_M
                    panda.move_to_pose(pose, speed_factor=0.02,
                                       stiffness=1.6 * BASE_STIFFNESS)
                    panda.recover()

                    result = _run_stage2(panda, pipeline, rack_point, rack_line,
                                         corner, m, c, log_dir, frame_id,
                                         target_slot)
                    return result

                # Adaptive compliance: softer for a large correction, stiffer
                # for a fine one.
                if abs(dx) > LARGE_STEP_THRESHOLD_M or abs(dy) > LARGE_STEP_THRESHOLD_M:
                    stiffness = 0.7 * BASE_STIFFNESS
                    speed = 0.02
                else:
                    stiffness = 1.45 * BASE_STIFFNESS
                    speed = 0.01

                if status == "No Spring":
                    # Bigger blind step when there is nothing to measure.
                    dy *= 2.5
                    stiffness = 0.8 * BASE_STIFFNESS

                _apply_correction(panda, dx, dy, dtheta, z_stage1, stiffness, speed)
                time.sleep(0.3)

            print(f"[align] stage 1 exhausted on cycle {stage1_cycle}, restarting")

    finally:
        if save_video and video_writer is not None:
            stop_recording.set()
            if record_thread is not None:
                record_thread.join()
            video_writer.release()
            print(f"[video] saved {video_path}")


def _run_stage2(panda, pipeline, rack_point, rack_line, corner,
                m, c, log_dir, frame_id, target_slot):
    """
    Close-range correction pass, then insertion.

    Returns True if alignment was confirmed, False if the attempt limit was
    reached and the rack was released best-effort.
    """
    for attempt in range(1, MAX_ALIGNMENT_ATTEMPTS + 1):
        frames = pipeline.wait_for_frames()
        rgb_image = np.asanyarray(frames.get_color_frame().get_data())

        (distance, angle, status, dx_action, dy_action,
         vertical_diff, horizontal_diff, spring_center,
         line_angle, line_info, spring_crop, stage_type) = \
            analyze_rack_alignment_stage(
                rgb_image=rgb_image,
                rack_point=rack_point,
                rack_line=rack_line,
                threshold_type="stage2",
                top_spring=FINE_SPRING_CROP["top"],
                bottom_spring=FINE_SPRING_CROP["bottom"],
                left_spring=FINE_SPRING_CROP["left"],
                right_spring=FINE_SPRING_CROP["right"],
                save_debug=True, save_path=DEBUG_IMAGE_PATH,
                ANGLE_TOL=ANGLE_TOLERANCE_DEG)

        frame_id += 1
        frame_prefix = os.path.join(log_dir, f"frame_{frame_id:04d}")
        cv2.imwrite(frame_prefix + ".png", rgb_image)
        save_alignment_metadata(
            path=frame_prefix + ".txt",
            spring_center=spring_center, rack_point=rack_point,
            corner=corner, rack_line_m=m, rack_line_c=c,
            distance=distance, angle_center=angle,
            dx_action=dx_action, dy_action=dy_action,
            vertical_diff=vertical_diff, horizontal_diff=horizontal_diff,
            spring_crop=spring_crop, stage_type=stage_type,
            line_info=line_info, line_angle=line_angle)

        dx = (-STEP_SMALL_M if dx_action == "Move Left"
              else STEP_SMALL_M if dx_action == "Move Right" else 0)
        dy = (-STEP_SMALL_M if dy_action == "Move Up"
              else STEP_SMALL_M if dy_action == "Move Down" else 0)
        dtheta = _rotation_step(line_angle)

        print(f"[stage2] attempt={attempt} dx={dx:.4f} dy={dy:.4f} "
              f"dtheta={dtheta:.2f}")

        aligned = (dx_action == "No Move" and dy_action == "No Move"
                   and line_angle is not None
                   and abs(line_angle) <= ANGLE_TOLERANCE_DEG)

        if aligned:
            print("[align] alignment confirmed, inserting")
            _release_and_retract(panda, pipeline, target_slot,
                                 aligned=True, attempts=attempt)
            return True

        _apply_correction(panda, dx, dy, dtheta, Z_FINE_M,
                          1.7 * BASE_STIFFNESS, 0.01)
        time.sleep(0.5)

    # The reference point can sit right on a decision boundary and oscillate,
    # so the loop can end without ever satisfying the strict window. The rack
    # is placed anyway to leave the cell in a safe state, but the caller is
    # told this placement was never confirmed.
    print("[align] stage 2 attempt limit reached, releasing without confirmation")
    _release_and_retract(panda, pipeline, target_slot,
                         aligned=False, attempts=MAX_ALIGNMENT_ATTEMPTS)
    return False


def solve_ik(T_goal, q_start):
    """Wrapper so the IK solver is imported lazily and only in one place."""
    from control.slot_localisation import solve_ik_external
    return solve_ik_external(T_goal, q_start)
