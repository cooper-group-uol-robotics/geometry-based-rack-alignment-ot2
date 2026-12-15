"""
Configuration of the robot PC.

Network addresses, robot hostname, calibration matrices, slot offsets and
alignment parameters. Installation-specific values are read from environment
variables (see .env.example).
"""

import os
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent


def _env(name, default):
    return os.environ.get(name, default)


def _env_float(name, default):
    return float(os.environ.get(name, default))


# network
# The vision PC runs two Flask servers: background segmentation and deck pose
# estimation. The robot PC connects out to both.
VISION_PC_HOST = _env("VISION_PC_HOST", "vision-pc.local")
SEGMENTATION_PORT = int(_env("SEGMENTATION_PORT", "5001"))
DECK_POSE_PORT = int(_env("DECK_POSE_PORT", "4001"))

SEGMENTATION_URL = f"http://{VISION_PC_HOST}:{SEGMENTATION_PORT}"
DECK_POSE_URL = f"http://{VISION_PC_HOST}:{DECK_POSE_PORT}"

# This machine's own Flask server, which the OT-2 controller calls.
RACK_SERVER_HOST = _env("RACK_SERVER_HOST", "0.0.0.0")
RACK_SERVER_PORT = int(_env("RACK_SERVER_PORT", "5001"))

# The OT-2 controller PC, which this machine calls back when racks are ready.
OT2_CONTROLLER_HOST = _env("OT2_CONTROLLER_HOST", "ot2-controller.local")
OT2_CONTROLLER_PORT = int(_env("OT2_CONTROLLER_PORT", "5000"))

# robot
# Franka Control Interface address.
FRANKA_HOSTNAME = _env("FRANKA_HOSTNAME", "franka-robot.local")

# Inverse kinematics runs in a separate interpreter because roboticstoolbox
# and the Franka driver need incompatible environments. Point these at the
# Python binary of the IK environment and at utils/ik_solver.py.
IK_PYTHON_BIN = _env("IK_PYTHON_BIN", "python")
IK_SOLVER_SCRIPT = _env("IK_SOLVER_SCRIPT", str(REPO_ROOT / "utils" / "ik_solver.py"))

# notifications (optional)
# Progress images are posted to Slack during a run. Leave SLACK_BOT_TOKEN
# unset to disable notifications; the code degrades to printing instead.
SLACK_BOT_TOKEN = os.environ.get("SLACK_BOT_TOKEN")
SLACK_CHANNEL_ID = os.environ.get("SLACK_CHANNEL_ID")

# camera and hand-eye calibration
COLOR_WIDTH, COLOR_HEIGHT, COLOR_FPS = 1920, 1080, 30
DEPTH_WIDTH, DEPTH_HEIGHT, DEPTH_FPS = 1280, 720, 30

# Camera frame to end-effector frame. Re-run hand-eye calibration and replace
# this if the camera is remounted.
T_CAM_EE = np.array([
    [ 0.01234,  0.99895,  0.04404, -0.055  ],
    [-0.99988,  0.01192,  0.00990,  0.0335 ],
    [ 0.00937, -0.04416,  0.99898, -0.01893],
    [ 0.0,      0.0,      0.0,      1.0    ],
])

# deck feature and slot offsets
# Recessed rounded rectangle in the OT-2 deck plate (Sec. II-B).
DECK_FEATURE_LONG_M = 0.104
DECK_FEATURE_SHORT_M = 0.028
DECK_FEATURE_PROMPT = "rounded rectangle"

# Translation from the deck-feature centre to each slot origin, in the
# feature frame (calibrated once).
SLOT_OFFSETS = {
    "slot 1": (0.078,  0.135),
    "slot 2": (0.078,  0.000),
    "slot 3": (0.078, -0.134),
    "slot 4": (0.173,  0.137),
    "slot 5": (0.173,  0.000),
    "slot 6": (0.173, -0.133),
}

# rack edge extraction
# Margin removed from the background-segmented image before Sobel filtering,
# to exclude residual pixels along the mask boundary.
RACK_CROP_TOP = 200
RACK_CROP_BOTTOM = 200
RACK_CROP_LEFT = 200
RACK_CROP_RIGHT = 200

SOBEL_THRESHOLD = 30
EDGE_BAND_HALF_HEIGHT = 50
MIN_EDGE_POINTS = 50
RANSAC_ITERATIONS = 200
RANSAC_INLIER_PX = 3.0

# spring detection
SPRING_MODEL_PATH = _env("SPRING_MODEL_PATH", str(REPO_ROOT / "models" / "spring_yolov9c_seg.pt"))
SPRING_CONF_THRESHOLD = _env_float("SPRING_CONF_THRESHOLD", "0.7")

# Spring search region: cropped at the coarse height (neighbouring slots in
# view), full frame at the fine height.
COARSE_SPRING_CROP = dict(top=300, bottom=200, left=400, right=400)
FINE_SPRING_CROP = dict(top=0, bottom=0, left=0, right=0)

# alignment tolerances
# Acceptance windows (px) for the corner-spring displacement (a_h, a_v),
# measured from correctly seated labware (Sec. II-D).
COARSE_VERTICAL_WINDOW_PX = (35, 45)
COARSE_HORIZONTAL_WINDOW_PX = (225, 235)
FINE_VERTICAL_WINDOW_PX = (15, 25)
FINE_HORIZONTAL_WINDOW_PX = (185, 195)

# Maximum accepted angle between the rack edge and the target-slot edge.
ANGLE_TOLERANCE_DEG = 0.2
ROTATION_STEP_DEG = 0.4

# Translation increments; the larger step is used when the pixel error
# exceeds LARGE_STEP_THRESHOLD_PX.
STEP_SMALL_M = 0.0012
STEP_LARGE_M = 0.0040
LARGE_STEP_THRESHOLD_PX = 20

MAX_ALIGNMENT_ATTEMPTS = 50

# End-effector heights for coarse (about 100 mm labware-slot clearance) and
# fine (about 10 mm) alignment.
Z_APPROACH_M = 0.328
Z_FINE_M = 0.259

# output directories
VIDEO_DIR = _env("VIDEO_DIR", "run_videos")
LOG_DIR = _env("LOG_DIR", "run_logs")
