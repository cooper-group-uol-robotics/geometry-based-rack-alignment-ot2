"""
Pose-estimated grasping of labware on the trolley (paper: "pose-estimated
grasp" condition).

Instead of picking the labware at a fixed, taught pose, the robot observes it
with the wrist camera, asks the SAM-6D pose server for its 6D pose, and
computes a top-down grasp from that estimate. Because the estimated pose is
not exactly centred, the labware ends up at a varying offset in the gripper,
which the coarse-to-fine alignment then has to absorb.

    from control.pose_estimated_grasp import pose_estimated_grasp
    pose_estimated_grasp(panda, gripper, rack="white")

Steps:
  1. move to the observation pose above the trolley;
  2. capture one aligned RGB-D frame (640x480) and POST it to the SAM-6D
     server (vision_server/sam6d_pose_server.py);
  3. resolve the 180-degree symmetry of the returned pose by keeping yaw in
     [-90, 90] deg and forcing the object z-axis upwards;
  4. transform to the robot base frame, keep only the yaw (top-down grasp),
     and move above the labware at APPROACH_Z_M using inverse kinematics;
  5. descend to GRASP_Z_M and close the gripper.
"""

import os
import tempfile

import numpy as np
import pyrealsense2 as rs
import requests
from scipy.spatial.transform import Rotation as R

from config import FRANKA_HOSTNAME  # noqa: F401  (documents the robot used)
from control.slot_localisation import solve_ik_external

SAM6D_POSE_URL = os.environ.get(
    "SAM6D_POSE_URL",
    f"http://{os.environ.get('VISION_PC_HOST', 'vision-pc.local')}:"
    f"{os.environ.get('SAM6D_PORT', '6000')}/pose")
REALSENSE_SERIAL = os.environ.get("REALSENSE_SERIAL")  # optional

# Hand-eye transform (camera -> end effector) used in the pose-estimated-grasp
# trials. Re-run hand-eye calibration if the camera is remounted.
T_CAM_EE_GRASP = np.array([
    [ 0.01234,  0.99895,  0.04404, -0.05845],
    [-0.99988,  0.01192,  0.00990,  0.02930],
    [ 0.00937, -0.04416,  0.99898, -0.01893],
    [ 0.0,      0.0,      0.0,      1.0    ],
])

# Observation pose above the trolley, taught for one cell.
Q_OBSERVE = [1.6245797046670103, -0.11402809741964566, -0.08876788540685361,
             -1.4589830255597422, -0.07862584180588267, 1.432335729651981,
             0.7393831875382199]

APPROACH_Z_M = 0.23      # gripper height above the labware before descending
GRASP_Z_M = 0.13         # gripper height at which the labware is grasped
GRIPPER_GRASP = (0.05, 0.02, 20, 0.04, 0.04)  # width, speed, force, eps_in, eps_out
SPEED_OBSERVE = 0.05
SPEED_APPROACH = 0.02


def capture_rgbd(width=640, height=480, warmup=30):
    """Capture one depth frame aligned to the colour frame."""
    pipeline = rs.pipeline()
    cfg = rs.config()
    if REALSENSE_SERIAL:
        cfg.enable_device(REALSENSE_SERIAL)
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, 30)
    pipeline.start(cfg)
    try:
        for _ in range(warmup):
            pipeline.wait_for_frames()
        frames = rs.align(rs.stream.color).process(pipeline.wait_for_frames())
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        if not color or not depth:
            raise RuntimeError("RealSense frame capture failed")
        return np.asanyarray(color.get_data()), np.asanyarray(depth.get_data())
    finally:
        pipeline.stop()


def request_pose(rgb, depth, rack):
    """Send the frame to the SAM-6D server and return T_obj_cam (4x4)."""
    import cv2
    tmp = tempfile.mkdtemp()
    rgb_path, depth_path = os.path.join(tmp, "rgb.png"), os.path.join(tmp, "depth.png")
    cv2.imwrite(rgb_path, rgb)
    cv2.imwrite(depth_path, depth)
    with open(rgb_path, "rb") as f_rgb, open(depth_path, "rb") as f_depth:
        response = requests.post(SAM6D_POSE_URL,
                                 files={"rgb": f_rgb, "depth": f_depth},
                                 data={"rack": rack}, timeout=300)
    reply = response.json()
    if "T_obj_cam" not in reply:
        raise RuntimeError(f"pose not found in server response: {reply}")
    return np.array(reply["T_obj_cam"])


def clamp_symmetric_yaw(T, yaw_range=(-90.0, 90.0)):
    """Resolve the 180-degree symmetry of rectangular labware."""
    t = T[:3, 3]
    R_obj = T[:3, :3]
    if R_obj[2, 2] < 0:  # object upside down: flip about x
        R_obj = R_obj @ R.from_euler("x", 180, degrees=True).as_matrix()
    roll, pitch, yaw = R.from_matrix(R_obj).as_euler("xyz", degrees=True)
    yaw = ((yaw + 180) % 360) - 180
    if yaw < yaw_range[0]:
        yaw += 180
    elif yaw > yaw_range[1]:
        yaw -= 180
    T_new = np.eye(4)
    T_new[:3, :3] = R.from_euler("xyz", [roll, pitch, yaw], degrees=True).as_matrix()
    T_new[:3, 3] = t
    return T_new


def top_down_grasp_goal(T_base_obj, approach_z=APPROACH_Z_M):
    """Top-down gripper pose above the object, keeping only its yaw."""
    yaw = R.from_matrix(T_base_obj[:3, :3]).as_euler("xyz", degrees=True)[2]
    yaw = ((yaw + 180) % 360) - 180
    if yaw < 0:
        yaw += 180
    T_goal = np.eye(4)
    T_goal[:3, :3] = R.from_euler("xyz", [-180, 0, yaw], degrees=True).as_matrix()
    T_goal[:3, 3] = T_base_obj[:3, 3]
    T_goal[2, 3] = approach_z
    U, _, Vt = np.linalg.svd(T_goal[:3, :3])  # re-orthonormalise
    R_fix = U @ Vt
    if np.linalg.det(R_fix) < 0:
        U[:, -1] *= -1
        R_fix = U @ Vt
    T_goal[:3, :3] = R_fix
    return T_goal


def pose_estimated_grasp(panda, gripper, rack="white"):
    """Observe, estimate the labware pose with SAM-6D, and grasp it."""
    panda.move_to_joint_position(Q_OBSERVE, speed_factor=SPEED_OBSERVE)

    rgb, depth = capture_rgbd()
    T_obj_cam = clamp_symmetric_yaw(request_pose(rgb, depth, rack))

    T_base_ee = np.eye(4)
    pose = panda.get_pose()
    T_base_ee[:3, :3], T_base_ee[:3, 3] = pose[:3, :3], pose[:3, 3]
    T_base_obj = T_base_ee @ T_CAM_EE_GRASP @ T_obj_cam

    T_goal = top_down_grasp_goal(T_base_obj)
    q_target = solve_ik_external(T_goal, np.array(panda.get_state().q, float))
    if q_target is None:
        raise RuntimeError("IK failed for the grasp approach pose")
    panda.move_to_joint_position(q_target, speed_factor=SPEED_APPROACH)

    position = panda.get_position().copy()
    position[2] = GRASP_Z_M
    panda.move_to_pose(position, panda.get_orientation(), speed_factor=SPEED_APPROACH)
    gripper.grasp(*GRIPPER_GRASP)
    return T_base_obj
