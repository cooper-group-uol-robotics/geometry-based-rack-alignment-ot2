"""
SAM-6D labware pose server, used for the pose-estimated grasp condition.

Runs on the vision PC (GPU). The robot posts one aligned RGB-D frame of the
labware on the trolley together with the labware name; the server runs SAM-6D
instance segmentation and pose estimation against that labware's CAD model
and returns the object pose in the camera frame, T_obj_cam (4x4).

    python vision_server/sam6d_pose_server.py

    POST /pose   form fields:  rgb (png), depth (png, uint16 mm), rack (name)
                 response:     {"T_obj_cam": [[...] x4], ...}

SAM-6D itself is not part of this repository. Install it separately
(https://github.com/JiehongLin/SAM-6D) together with custom-object inference
scripts that read a single RGB-D frame and print the estimated 4x4 pose, and
point SAM6D_ROOT at that checkout. For each labware type, provide the CAD
model (<name>_rack.ply, millimetres) and the templates rendered from it with
SAM-6D's renderer under SAM6D_DATA_DIR. See vision_server/README.md.
"""

import json
import os
import shutil
import subprocess

from flask import Flask, jsonify, request

app = Flask(__name__)

# --- installation-specific paths (set in .env) ---
SAM6D_ROOT = os.environ.get("SAM6D_ROOT", "/path/to/SAM-6D")
SAM6D_DATA_DIR = os.environ.get("SAM6D_DATA_DIR",
                                os.path.join(SAM6D_ROOT, "Data", "labware"))
SAM6D_CAMERA_JSON = os.environ.get("SAM6D_CAMERA_JSON",
                                   os.path.join(SAM6D_DATA_DIR, "camera.json"))
SAM6D_PYTHON = os.environ.get("SAM6D_PYTHON", "python")
SAM6D_PORT = int(os.environ.get("SAM6D_PORT", "6000"))

SEGMENTATION_SCRIPT = os.path.join(
    SAM6D_ROOT, "Instance_Segmentation_Model_Chem", "run_inference_custom_chemistry.py")
POSE_SCRIPT = os.path.join(
    SAM6D_ROOT, "Pose_Estimation_Model_Chem", "run_inference_custom_chemistry.py")
POSE_CONFIG = os.path.join(SAM6D_ROOT, "Pose_Estimation_Model_Chem", "config", "base.yaml")

# Labware names accepted in the "rack" field, as used in the experiments.
# Each needs <name>_rack.ply and <name>_rack/templates under SAM6D_DATA_DIR.
RACK_NAMES = ("black", "blue", "white", "reservoir")


def rack_config(name):
    return {
        "cad": os.path.join(SAM6D_DATA_DIR, f"{name}_rack.ply"),
        "templates": os.path.join(SAM6D_DATA_DIR, f"{name}_rack", "templates"),
    }


frame_counter = 1


def parse_pose_matrix(stdout):
    """Read the 4x4 pose that the pose-estimation script prints to stdout."""
    rows = []
    for line in stdout.strip().split("\n"):
        line = line.strip()
        if line.startswith("[[") or (line.startswith("[") and rows):
            rows.append(line)
        if len(rows) == 4:
            break
    if len(rows) < 4:
        raise ValueError("pose matrix not found in SAM-6D output")
    return [[float(x) for x in r.replace("[", "").replace("]", "").split()]
            for r in rows]


@app.route("/pose", methods=["POST"])
def handle_pose():
    global frame_counter
    frame_id = frame_counter
    frame_counter += 1

    rack_name = request.form.get("rack", "black").lower()
    if rack_name not in RACK_NAMES:
        return jsonify({"error": f"invalid rack '{rack_name}', "
                                 f"expected one of {list(RACK_NAMES)}"}), 400
    if "rgb" not in request.files or "depth" not in request.files:
        return jsonify({"error": "missing 'rgb' or 'depth' file"}), 400

    cfg = rack_config(rack_name)
    work_dir = os.path.join(SAM6D_DATA_DIR, "runs")
    seg_dir = os.path.join(work_dir, "segmented")
    out_dir = os.path.join(work_dir, "outputs")
    rgb_archive_dir = os.path.join(work_dir, "saved_rgb")
    for d in (seg_dir, out_dir, rgb_archive_dir):
        os.makedirs(d, exist_ok=True)

    rgb_path = os.path.join(seg_dir, f"rgb_{frame_id}.png")
    depth_path = os.path.join(seg_dir, f"depth_{frame_id}.png")
    seg_json_path = os.path.join(seg_dir, f"segmented_rack_{frame_id}.json")
    seg_vis_path = os.path.join(out_dir, f"segmented_rack_{frame_id}.png")
    pose_vis_path = os.path.join(out_dir, f"6Dpose_rack_{frame_id}.png")
    pose_json_path = os.path.join(out_dir, f"6Dpose_{frame_id}.json")

    request.files["rgb"].save(rgb_path)
    request.files["depth"].save(depth_path)
    shutil.copy(rgb_path, os.path.join(rgb_archive_dir, f"rgb_{frame_id}.png"))

    # 1) instance segmentation (FastSAM proposals matched to CAD templates)
    subprocess.run([
        SAM6D_PYTHON, SEGMENTATION_SCRIPT,
        "--segmentor_model", "fastsam",
        "--output_dir", seg_dir,
        "--cad_path", cfg["cad"],
        "--rgb_path", rgb_path,
        "--depth_path", depth_path,
        "--cam_path", SAM6D_CAMERA_JSON,
        "--template_path", cfg["templates"],
        "--out_json_name", seg_json_path,
        "--save_vis_path", seg_vis_path,
    ])

    # 2) pose estimation on the segmented instance
    result = subprocess.run([
        SAM6D_PYTHON, POSE_SCRIPT,
        "--model", "pose_estimation_model",
        "--config", POSE_CONFIG,
        "--output_dir", seg_dir,
        "--cad_path", cfg["cad"],
        "--rgb_path", rgb_path,
        "--depth_path", depth_path,
        "--cam_path", SAM6D_CAMERA_JSON,
        "--seg_path", seg_json_path,
        "--template_path", cfg["templates"],
        "--save_path", pose_vis_path,
    ], capture_output=True, text=True)
    print(result.stdout)

    try:
        T_obj_cam = parse_pose_matrix(result.stdout)
        with open(pose_json_path, "w") as f:
            json.dump({"T_obj_cam": T_obj_cam}, f, indent=2)
    except Exception as exc:
        return jsonify({"error": "failed to extract pose", "details": str(exc),
                        "raw_output": result.stdout}), 500
    finally:
        for p in (rgb_path, depth_path):
            if os.path.exists(p):
                os.remove(p)

    return jsonify({
        "frame_id": frame_id,
        "rack": rack_name,
        "T_obj_cam": T_obj_cam,
        "saved_pose_json": pose_json_path,
        "saved_segmented_image": seg_vis_path,
        "saved_pose_image": pose_vis_path,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=SAM6D_PORT)
