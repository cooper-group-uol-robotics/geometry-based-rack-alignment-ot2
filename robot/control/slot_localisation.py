"""
Global slot localisation and rack pickup.

The OT-2 deck has a recessed rounded-rectangle feature machined into its
aluminium plate. That feature is part of the instrument, so its position
relative to the slots is fixed and does not have to be re-measured whenever
something is moved, which is the drawback of a stick-on fiducial.

The wrist camera images the feature, the vision PC segments it and solves PnP
for its pose, and the stored feature-to-slot offsets then give the requested
slot pose in the robot base frame:

    T_base_slot = T_base_ee @ T_cam_ee @ T_cam_feature @ T_feature_slot

Two entry points are used by the exchange server:
  pick_rack_and_get_pose  - localise the slot, then grasp and lift the rack
                            currently sitting in it
  detect_slot_pose_only   - localise the slot without touching it, used when
                            the deck starts empty
"""

import base64
import os
import subprocess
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
    COLOR_FPS, COLOR_HEIGHT, COLOR_WIDTH,
    DECK_FEATURE_LONG_M, DECK_FEATURE_PROMPT, DECK_FEATURE_SHORT_M,
    DECK_POSE_URL,
    DEPTH_FPS, DEPTH_HEIGHT, DEPTH_WIDTH,
    FRANKA_HOSTNAME,
    IK_PYTHON_BIN, IK_SOLVER_SCRIPT,
    SLOT_OFFSETS,
    T_CAM_EE,
    VIDEO_DIR,
)
from utils import notifications

# Height the gripper is commanded to above a slot before descending onto the
# rack, and the height used for the waypoint above slot 2 on the way out.
GRASP_APPROACH_Z_M = 0.25
TRANSIT_WAYPOINT_Z_M = 0.37

# Gripper command for grasping a rack: width, speed, force, and tolerances.
GRASP_PARAMS = (0.053, 0.01, 1.0, 0.025, 0.025)

# Filled in by initialize_camera.
CAMERA_PARAMS = None
DEPTH_SCALE = None


def solve_ik_external(T_goal, q_start):
    """
    Solve inverse kinematics in a separate interpreter.

    roboticstoolbox and the Franka driver need different environments, so the
    solver runs as a subprocess and communicates through argv and stdout.
    Returns the joint vector, or None if no solution was found.
    """
    args = ([IK_PYTHON_BIN, IK_SOLVER_SCRIPT]
            + T_goal.flatten().tolist()
            + q_start.tolist())

    result = subprocess.run(list(map(str, args)), capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"IK solver failed:\n{result.stderr}")

    if "IK_FAIL" in result.stdout:
        return None

    return np.array(list(map(float, result.stdout.split())))


def initialize_camera():
    """Start the RealSense pipeline and record its intrinsics."""
    global CAMERA_PARAMS, DEPTH_SCALE

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT,
                         rs.format.bgr8, COLOR_FPS)
    config.enable_stream(rs.stream.depth, DEPTH_WIDTH, DEPTH_HEIGHT,
                         rs.format.z16, DEPTH_FPS)

    profile = pipeline.start(config)

    # Discard the first frames so auto-exposure has settled before the first
    # detection is attempted.
    for _ in range(10):
        pipeline.wait_for_frames()

    sensor = profile.get_device().first_color_sensor()
    sensor.set_option(rs.option.enable_auto_exposure, 1)

    color_intrinsics = profile.get_stream(
        rs.stream.color).as_video_stream_profile().get_intrinsics()

    depth_sensor = profile.get_device().first_depth_sensor()
    DEPTH_SCALE = depth_sensor.get_depth_scale()

    CAMERA_PARAMS = {
        "fx": color_intrinsics.fx,
        "fy": color_intrinsics.fy,
        "cx": color_intrinsics.ppx,
        "cy": color_intrinsics.ppy,
        "depth_scale": DEPTH_SCALE,
    }

    print(f"[camera] fx={CAMERA_PARAMS['fx']:.1f} fy={CAMERA_PARAMS['fy']:.1f} "
          f"depth scale={DEPTH_SCALE}")

    return pipeline


def check_pose_server():
    """Return True if the deck pose server is reachable."""
    try:
        response = requests.get(f"{DECK_POSE_URL}/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"[pose] connected to {DECK_POSE_URL}, "
                  f"model loaded: {data.get('model_loaded', False)}")
            return True
    except Exception as exc:
        print(f"[pose] cannot reach {DECK_POSE_URL}: {exc}")
    return False


def get_pose_from_server(rgb_image, depth_image,
                         prompt=DECK_FEATURE_PROMPT, return_images=True):
    """Send a frame to the deck pose server and return the feature pose."""
    _, rgb_encoded = cv2.imencode(".png", rgb_image)
    rgb_b64 = base64.b64encode(rgb_encoded.tobytes()).decode("utf-8")

    _, depth_encoded = cv2.imencode(".png", depth_image)
    depth_b64 = base64.b64encode(depth_encoded.tobytes()).decode("utf-8")

    payload = {
        "rgb": rgb_b64,
        "depth": depth_b64,
        "camera_params": CAMERA_PARAMS,
        "prompt": prompt,
        "real_width_m": DECK_FEATURE_LONG_M,
        "real_height_m": DECK_FEATURE_SHORT_M,
        "return_images": return_images,
    }

    response = requests.post(f"{DECK_POSE_URL}/pose", json=payload, timeout=30)
    if response.status_code != 200:
        raise RuntimeError(f"Pose server error: {response.text}")

    result = response.json()
    if not result["success"]:
        raise ValueError(f"Pose estimation failed: {result.get('error')}")

    T_cam_feature = np.array(result["T"])
    info = result["info"]

    images = None
    if return_images and "images" in result:
        images = {}
        for name, b64_data in result["images"].items():
            img_bytes = base64.b64decode(b64_data)
            img_array = np.frombuffer(img_bytes, dtype=np.uint8)
            images[name] = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    return T_cam_feature, info, images


def send_detection_images(images, target_slot, info):
    """Post the segmentation and pose visualisations for run monitoring."""
    if not images:
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(VIDEO_DIR, exist_ok=True)

    if "pose" in images:
        pose_path = os.path.join(VIDEO_DIR, f"deck_pose_{target_slot}_{timestamp}.png")
        cv2.imwrite(pose_path, images["pose"])
        notifications.send_image(
            pose_path,
            title=f"Deck pose - {target_slot}",
            comment=(f"yaw {info['yaw_deg']:.1f} deg, "
                     f"distance {info['distance_m']:.3f} m, "
                     f"reprojection error {info['reprojection_error_px']:.2f} px"),
        )

    if "mask" in images:
        mask_path = os.path.join(VIDEO_DIR, f"deck_mask_{target_slot}_{timestamp}.png")
        cv2.imwrite(mask_path, images["mask"])
        notifications.send_image(
            mask_path,
            title=f"Deck feature segmentation - {target_slot}",
            comment="Segmented deck feature with ordered corners",
        )


def draw_axes(image, center_2d, x_axis_2d, y_axis_2d, axis_length=60):
    """Draw the feature coordinate frame on a frame for local display."""
    center = (int(center_2d[0]), int(center_2d[1]))

    x_end = (int(center_2d[0] + axis_length * x_axis_2d[0]),
             int(center_2d[1] + axis_length * x_axis_2d[1]))
    cv2.arrowedLine(image, center, x_end, (0, 0, 255), 3, tipLength=0.2)

    y_end = (int(center_2d[0] + axis_length * y_axis_2d[0]),
             int(center_2d[1] + axis_length * y_axis_2d[1]))
    cv2.arrowedLine(image, center, y_end, (0, 255, 0), 3, tipLength=0.2)

    cv2.circle(image, center, 6, (255, 0, 0), -1)
    return image


def detect_deck_feature_pose(pipeline, panda, target_slot,
                             video_writer=None,
                             prompt=DECK_FEATURE_PROMPT,
                             **kwargs):
    """
    Localise the requested slot from the intrinsic deck feature.

    Loops on the camera until the pose server returns a valid detection.
    Returns (T_target, T_slot2, annotated_frame). T_slot2 is the pose of
    slot 2, used as an intermediate waypoint when leaving the deck.
    """
    if target_slot not in SLOT_OFFSETS:
        raise ValueError(f"Unknown slot: {target_slot}")

    dx, dy = SLOT_OFFSETS[target_slot]
    dx_slot2, dy_slot2 = SLOT_OFFSETS["slot 2"]

    T_feature_target = np.eye(4)
    T_feature_target[0, 3] = dx
    T_feature_target[1, 3] = dy

    T_feature_slot2 = np.eye(4)
    T_feature_slot2[0, 3] = dx_slot2
    T_feature_slot2[1, 3] = dy_slot2

    print(f"[pose] locating {target_slot} from the deck feature")
    align = rs.align(rs.stream.color)

    while True:
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()

        if not color_frame or not depth_frame:
            continue

        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())

        try:
            T_cam_feature, info, server_images = get_pose_from_server(
                color_image, depth_image, prompt, return_images=True)

            ee_pose = panda.get_pose()
            T_base_ee = np.eye(4)
            T_base_ee[:3, :3] = ee_pose[:3, :3]
            T_base_ee[:3, 3] = ee_pose[:3, 3]

            T_base_target = T_base_ee @ T_CAM_EE @ T_cam_feature @ T_feature_target
            T_cmd = T_base_target.copy()
            T_cmd[2, 3] = GRASP_APPROACH_Z_M

            # Keep the gripper pointing straight down and take only the yaw
            # from the detection.
            try:
                euler = R.from_matrix(T_cmd[:3, :3]).as_euler("xyz", degrees=True)
                measured_yaw = euler[2]
            except Exception:
                measured_yaw = info.get("yaw_deg", 0)

            T_cmd[:3, :3] = R.from_euler(
                "xyz", [-180.0, 0.0, measured_yaw], degrees=True).as_matrix()

            T_base_slot2 = T_base_ee @ T_CAM_EE @ T_cam_feature @ T_feature_slot2

            display_image = color_image.copy()
            draw_axes(display_image,
                      info.get("center_2d", [0, 0]),
                      info.get("x_axis_2d", [0, 1]),
                      info.get("y_axis_2d", [1, 0]))

            print(f"[pose] {target_slot} located")
            send_detection_images(server_images, target_slot, info)

            if video_writer is not None:
                video_writer.write(display_image)

            return T_cmd, T_base_slot2, display_image

        except Exception as exc:
            # Detection failed on this frame, keep trying with the next one.
            if video_writer is not None:
                video_writer.write(color_image)
            print(f"[pose] retrying, {exc}")
            continue


def _record_while(pipeline, video_writer):
    """Start a thread writing frames until the returned event is set."""
    if video_writer is None:
        return None, None

    stop = threading.Event()

    def record():
        while not stop.is_set():
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if color_frame:
                video_writer.write(np.asanyarray(color_frame.get_data()))

    thread = threading.Thread(target=record)
    thread.start()
    return stop, thread


def _stop_recording(stop, thread):
    if stop is not None:
        stop.set()
        thread.join()


def _open_video(video_dir, name):
    """Create a video writer, returning (writer, path)."""
    os.makedirs(video_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(video_dir, f"{name}_{timestamp}.avi")
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(path, fourcc, float(COLOR_FPS),
                             (COLOR_WIDTH, COLOR_HEIGHT))
    print(f"[video] recording {path}")
    return writer, path


def move_to_intermediate_waypoint(panda, T_base_slot2, pipeline, video_writer=None):
    """
    Move above slot 2 on the way out of the deck.

    Leaving a back-row slot straight upwards can clip neighbouring labware,
    so the arm passes over slot 2 first.
    """
    print("[motion] moving to the waypoint above slot 2")

    try:
        T_intermediate = np.eye(4)
        T_intermediate[0, 3] = T_base_slot2[0, 3]
        T_intermediate[1, 3] = T_base_slot2[1, 3]
        T_intermediate[2, 3] = TRANSIT_WAYPOINT_Z_M

        measured_yaw = 0.0
        try:
            euler = R.from_matrix(T_intermediate[:3, :3]).as_euler("xyz", degrees=True)
            measured_yaw = euler[2]
        except Exception:
            print("[motion] could not read yaw, using 0")

        T_intermediate[:3, :3] = R.from_euler(
            "xyz", [-180.0, 0.0, measured_yaw], degrees=True).as_matrix()

        q_current = np.array(panda.get_state().q, float)
        q_intermediate = solve_ik_external(T_intermediate, q_current)

        if q_intermediate is None:
            print("[motion] IK failed for the waypoint, skipping it")
            return

        stop, thread = _record_while(pipeline, video_writer)

        panda = panda_py.Panda(FRANKA_HOSTNAME)
        panda.move_to_joint_position(q_intermediate, speed_factor=0.02)
        print("[motion] reached the waypoint above slot 2")

        _stop_recording(stop, thread)

    except Exception as exc:
        print(f"[motion] failed to reach the waypoint: {exc}")


def move_to_target_with_recording(panda, T_target, pipeline,
                                  video_writer=None, approach_offset=0.10):
    """Move above the target, then descend onto it."""
    T_approach = T_target.copy()
    T_approach[2, 3] += approach_offset

    q_start = np.array(panda.get_state().q, float)
    q_target = solve_ik_external(T_approach, q_start)
    if q_target is None:
        raise RuntimeError("IK failed for the approach pose")

    stop, thread = _record_while(pipeline, video_writer)

    panda = panda_py.Panda(FRANKA_HOSTNAME)
    panda.set_default_behavior()
    panda.move_to_joint_position(q_target, speed_factor=0.02)
    print("[motion] reached the approach pose")

    print(f"[motion] descending {approach_offset * 100:.0f} cm")
    q_current = np.array(panda.get_state().q, float)
    q_lower = solve_ik_external(T_target, q_current)
    panda.move_to_joint_position(q_lower, speed_factor=0.02)
    print("[motion] reached the target pose")

    _stop_recording(stop, thread)


def grasp_with_recording(gripper, pipeline, video_writer=None, duration=2.0):
    """Close the gripper on the rack."""
    start_time = time.time()

    panda = panda_py.Panda(FRANKA_HOSTNAME)
    panda.set_default_behavior()
    gripper = libfranka.Gripper(FRANKA_HOSTNAME)
    gripper.grasp(*GRASP_PARAMS)

    if video_writer is not None:
        while time.time() - start_time < duration:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if color_frame:
                video_writer.write(np.asanyarray(color_frame.get_data()))

    print("[gripper] grasped")


def lift_with_recording(panda, pipeline, video_writer=None, lift_height=0.09):
    """Lift the grasped rack straight up out of the slot."""
    panda = panda_py.Panda(FRANKA_HOSTNAME)
    panda.set_default_behavior()

    current_pose = panda.get_pose()
    T_lift = np.eye(4)
    T_lift[:3, :3] = current_pose[:3, :3]
    T_lift[:3, 3] = current_pose[:3, 3]
    T_lift[2, 3] += lift_height

    stop, thread = _record_while(pipeline, video_writer)

    panda.recover()
    panda.move_to_pose(T_lift, speed_factor=0.01)
    panda.recover()

    if stop is not None:
        _stop_recording(stop, thread)
        # A short tail on the clip makes the lift easier to review.
        for _ in range(30):
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if color_frame:
                video_writer.write(np.asanyarray(color_frame.get_data()))

    print("[motion] lifted")


def pick_rack_and_get_pose(panda, gripper, pipeline, slot_name,
                           save_video=True, video_dir=VIDEO_DIR):
    """
    Localise a slot, then remove the rack currently sitting in it.

    Returns (T_target, detection_frame). T_target is reused later to place a
    fresh rack into the same slot without localising it again.
    """
    print(f"[pick] removing the rack from {slot_name}")

    video_writer = None
    video_path = None
    detection_frame = None

    if save_video:
        video_writer, video_path = _open_video(video_dir, f"1_pick_{slot_name}")

    try:
        T_target, T_slot2, detection_frame = detect_deck_feature_pose(
            pipeline, panda, slot_name, video_writer=video_writer)

        move_to_target_with_recording(panda, T_target, pipeline, video_writer)
        grasp_with_recording(gripper, pipeline, video_writer, duration=2.0)
        lift_with_recording(panda, pipeline, video_writer, lift_height=0.10)
        print(f"[pick] rack removed from {slot_name}")

        # Every slot except slot 1 leaves via the waypoint above slot 2.
        if slot_name in ["slot 2", "slot 3", "slot 4", "slot 5", "slot 6"]:
            move_to_intermediate_waypoint(panda, T_slot2, pipeline, video_writer)

    finally:
        if video_writer is not None:
            video_writer.release()
            print(f"[video] saved {video_path}")

    return T_target, detection_frame


def detect_slot_pose_only(panda, pipeline, slot_name,
                          save_video=True, video_dir=VIDEO_DIR):
    """
    Localise a slot without touching it.

    Used when the deck starts empty, so there is no rack to remove first. The
    returned pose has the same form as pick_rack_and_get_pose returns, so the
    placement routine consumes it unchanged.
    """
    print(f"[detect] locating {slot_name} on an empty deck")

    video_writer = None
    video_path = None

    if save_video:
        video_writer, video_path = _open_video(video_dir, f"0_detect_{slot_name}")

    try:
        T_target, _, detection_frame = detect_deck_feature_pose(
            pipeline, panda, slot_name, video_writer=video_writer)

        print(f"[detect] {slot_name} at "
              f"x={T_target[0, 3]:.4f} y={T_target[1, 3]:.4f} z={T_target[2, 3]:.4f}")

        notifications.send_message(
            f"Slot pose recorded for {slot_name}: "
            f"x={T_target[0, 3]:.4f} y={T_target[1, 3]:.4f} z={T_target[2, 3]:.4f}. "
            f"Deck is empty, collecting a fresh rack."
        )

        return T_target, detection_frame

    finally:
        if video_writer is not None:
            video_writer.release()
            print(f"[video] saved {video_path}")


if __name__ == "__main__":
    # Standalone check: localise slot 1 and pick the rack out of it.
    if not check_pose_server():
        raise SystemExit(f"Deck pose server not reachable at {DECK_POSE_URL}")

    panda = panda_py.Panda(FRANKA_HOSTNAME)
    panda.set_default_behavior()
    gripper = libfranka.Gripper(FRANKA_HOSTNAME)
    gripper.move(0.0555, 0.2)

    pipeline = initialize_camera()

    try:
        slot_pose, _ = pick_rack_and_get_pose(panda, gripper, pipeline, "slot 1")
        print("Slot pose in the robot base frame:")
        print(slot_pose)
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
