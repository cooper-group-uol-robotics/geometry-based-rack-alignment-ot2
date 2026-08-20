# -*- coding: utf-8 -*-
"""
Titration experiment controller.

Runs on the controller PC and coordinates the two robots for a full run of
four consecutive OT-2 experiments:

  1. ask the rack exchange server for the next set of labware and wait for it
  2. build the liquid-handling config and publish it over the SMB share
  3. release the OT-2 protocol and wait for it to report completion
  4. analyse the captured images and fit the colour transition
  5. repeat, then ask the robot to clear the deck

Two water reservoirs are configured, slot 10 for rounds 1 and 2 and slot 8
for rounds 3 and 4, so one full run does not exhaust the rinse water.

This file depends on the setting, utils, analysis and fit_functions packages
from the upstream titration workstation. See NOTICE.md and the ot2_controller
README for how to install them.
"""

import os
os.environ["MPLBACKEND"] = "Agg"
import matplotlib
matplotlib.use("Agg")
import signal
signal.signal(signal.SIGINT, signal.SIG_IGN)
import copy
import logging
import os
import sys
import time
import threading
from datetime import datetime
from typing import Optional

import requests
from flask import Flask, request, jsonify

from setting.setting_h2o2 import system_config_h2o2, transfer_config_h2o2
from utils.master_h2o2 import protocol_master_h2o2
from analysis.analysis_h2o2 import wellsegment_h2o2, plot_titration
from fit_functions.fitting_results import readtitration
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError

# Force UTF-8 output on Windows CMD / PowerShell
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

# network config

# The rack exchange server on the robot PC.
ROBOT_IP   = os.environ.get("ROBOT_HOST", "robot-pc.local")
ROBOT_PORT = int(os.environ.get("ROBOT_PORT", "5001"))

# This controller's own callback server. Both the robot and the OT-2 post here.
OT2_HOST = os.environ.get("CONTROLLER_HOST", "0.0.0.0")
OT2_PORT = int(os.environ.get("CONTROLLER_PORT", "5000"))

TOTAL_ROUNDS    = 4
ROBOT_TIMEOUT   = 43200        # 12 hrs max wait for robot
JUPYTER_TIMEOUT = 43200        # 12 hrs max wait for Jupyter experiment

# slack notifications
# Optional. Leave SLACK_BOT_TOKEN unset and the alerts become log lines.
SLACK_BOT_TOKEN = os.environ.get("SLACK_BOT_TOKEN")
SLACK_CHANNEL   = os.environ.get("SLACK_CHANNEL_ID")
slack_client    = WebClient(token=SLACK_BOT_TOKEN) if SLACK_BOT_TOKEN else None

def send_slack(text: str, mention: bool = True) -> None:
    """Post a run update. mention=True pings the channel for anything urgent."""
    if slack_client is None or not SLACK_CHANNEL:
        logger.info("Alert: %s", text)
        return
    try:
        payload = f"<!channel> {text}" if mention else text
        slack_client.chat_postMessage(channel=SLACK_CHANNEL, text=payload)
        logger.info("Slack alert sent: %s", text[:80])
    except Exception as e:
        logger.warning("Slack alert failed: %s", e)

# pipeline config

# Where results are written. Set OUTPUT_DIR to somewhere on this machine.
BASE_OUTPUT_DIR    = os.environ.get("OUTPUT_DIR", "output")
BASE_EXPERIMENT_ID = os.environ.get("EXPERIMENT_ID", "pH_experiment")

# Local mount point of the share the OT-2 reads its config from.
SMB_PATH        = os.environ.get("SMB_PATH", r"..\DriveSMB")
SMB_CONFIG_FILE = "ot2_system_config_h2o2.json"

# -- Camera settings
FRAME_INTERVAL = 2.5     # seconds between frames
STOP           = 0.0025  # acquisition stop time (hours)
SENSITIVITY    = 111

# -- Analysis & Fitting settings
PARAMS   = "hue" # choose the colour parameter: a* or hue
VOL_STEP = 4 # input the volume of each step for titrant (!!! this value should be consistent with transfer_4["vol"])
BOUNDARY             = 50 # Threshold used to identify the titration endpoint (a*: 2, pH: 50, wha: 230)
LARGER_THAN_BOUNDARY = False # Boolean (type), indicating whether the first data point is higher or lower than the boundary
LINEAR_FIRST         = False # Boolean (type), after separation of the data points, the first group will use linear fitting
FIT_METHODS          = ["biquad", "cubic"] # Curve fitting using a polynomial model

# -- System config (OT-2 hardware layout) -------------------------------------
# tiprack_1 for titration, tiprack_2 for titration and  pre-estimation, tiprack_3 for sample (h2o2, acid, or Ca2+ solution), tiprack_4 for buffer & indicator transfer and mixing during pre-estimation & titration
# reservoir_1 for sample (h2o2, acid, or Ca2+ solution), reservoir_2 for buffer & indicator, reservoir_3 for titrant (KMnO4, NaOH, EDTA), reservoir_4 for h2o (rinsing tips, rounds 3+), reservoir_5 for h2o (rinsing tips, rounds 1-2)
SYSTEM_DEFAULTS = {
    "tiprack_1": {"type": "opentrons_96_tiprack_20ul",  "pos": 1,  "offset": {"x":  0.10, "y": 0.30, "z": 0.20}},
    "tiprack_2": {"type": "opentrons_96_tiprack_20ul",  "pos": 6,  "offset": {"x":  0.50, "y": 0.20, "z": 0.30}},
    "tiprack_3": {"type": "opentrons_96_tiprack_300ul", "pos": 4,  "offset": {"x": -0.70, "y": 0.70, "z": 0.10}},
    "tiprack_4": {"type": "opentrons_96_tiprack_300ul", "pos": 11, "offset": {"x": -0.20, "y": 0.90, "z": 0.00}},
    "reservoir_1": {"pos": 2},
    "reservoir_2": {"pos": 9},
    "reservoir_3": {"pos": 7},
    "reservoir_4": {"pos": 8},
    "reservoir_5": {"pos": 10},  # second water reservoir, used for rounds 1 & 2
    "plate_1":   {"offset": {"x": -0.10, "y": 0.20, "z": 0.80}},
    "pipette_1": {"type": "p300_multi_gen2", "mount": "left"},
    "pipette_2": {"type": "p20_single_gen2",  "mount": "right"},
}

# -- Transfer config (liquid-handling steps) ----------------------------------
# transfer_1: Buffer or Indicator addition, multi-channel pipette p300, tiprack_4
# transfer_2: Sample addition, multi-channel pipette p300, tiprack_3
# transfer_3: Pre-estimation (titrant), single-channel pipette, tiprack_2 E12-H12 (only number can change, e.g. E11-H11)
## Note: the input volume in transfer_3 is 20 uL, but within the titration_general_hadio.py, this aspiration was operated twice. So, 40 uL in total for each titrant is added
## Note: PARAMS, BOUNDARY, LARGER_THAN_BOUNDARY will be defined in section 'analysis & fitting settings'
# transfer_4: Titration, single_channel pipette p20, tiprack_1 & tiprack_2
TRANSFER_DEFAULTS = {
    "transfer_1": {
        "tiprack": ["A1:A12"],
        "vol": {"A1": 100},
        "locs": [["A1", "A1:A12"]], # for round 1: A1, for round 2: A2, for round 3: A3, for round 4: A4, and it will update automatically
        "blowout": True,
        "mix": None,
    },
    "transfer_2": {
        "tiprack": ["A1:A12"],
        "vol": 100,
        "locs": ["A1:A12", "A1:A12"],
        "blowout": True,
        "mix": None,
    },
    "transfer_3": {
        "tiprack": ["E12:H12"],
        "vol": 20,
        "locs": [["A1","E1:E12"],
                 ["A2","F1:F12"],
                 ["A3","G1:G12"],
                 ["A4","H1:H12"]],
        "mix": {"rep": 0, "vol": 20},
        "blowout": True,
        "params": PARAMS,
        "boundary": BOUNDARY,
        "larger_than_boundary": LARGER_THAN_BOUNDARY,
    },
    "transfer_4": {
        "tiprack": ["A1:H12", "A1:H12"],
        "vol": 4,
        "locs": [["A1","A1","A1","A1","A1","A1","A1","A1","A1","A1","A1","A1"],["A1:A12"]],
        "titration": [15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15], # input the number of titration steps for each column (!!! this value should be consistent with the total volume added in transfer_3 and VOL_STEP, e.g. 20 uL * 2 aspiration in transfer_3 / 5 uL in transfer_4 = 8 steps -> input 12 to have extra steps after endpoint for better curve fitting)
        "mix": {"rep": 0, "vol": 20},
        "blowout": True,
        "speed": {"aspirate": 1, "dispense": 1},
    },
}


# FLASK SERVER  (callbacks from Robot AND Jupyter (OT-2 Terminal), located in the PC connected to OT-2)

app                    = Flask(__name__)
_racks_ready_event     = threading.Event()
_cleanup_done_event    = threading.Event()
_experiment_done_event = threading.Event()
_robot_status          = {}
_jupyter_result        = {}
_pending_job           = {}       # set by run_experiment, cleared once Jupyter polls
_pending_job_lock      = threading.Lock()


@app.route("/racks_ready", methods=["POST"])
def racks_ready():
    data = request.json or {}
    _robot_status.update(data)
    print(f"\n  [ROBOT] Racks ready  round={data.get('round')}  status={data.get('status')}")
    _racks_ready_event.set()
    return jsonify({"status": "ok"})


@app.route("/cleanup_complete", methods=["POST"])
def cleanup_complete():
    data = request.json or {}
    _robot_status.update(data)
    print(f"\n  [ROBOT] Cleanup complete  status={data.get('status')}")
    _cleanup_done_event.set()
    return jsonify({"status": "ok"})


@app.route("/experiment_done", methods=["POST"])
def experiment_done():
    """Jupyter posts here when run_opentron_h2o2() finishes."""
    data = request.json or {}
    _jupyter_result.update(data)

    round_num = data.get("round")
    status    = data.get("status")
    error     = data.get("error", "")

    print(f"\n  [JUPYTER] Experiment done  round={round_num}  status={status}")
    if status == "failed":
        alert = f"🚨 OT-2 Round {round_num} FAILED"
        if "Hard limit" in error or "ALARM" in error:
            alert += " — ⚠️ *ALARM: Hard limit -C* detected!"
        if error:
            alert += f"\n```\n{error}\n```"
        send_slack(alert)

    _experiment_done_event.set()
    return jsonify({"status": "ok"})

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/get_experiment_request", methods=["GET"])
def get_experiment_request():
    """
    Jupyter polls this endpoint every few seconds.
    Returns ready=True + job details once stages 1+2 are done.
    Clears the job after first pickup so it is never delivered twice.
    """
    with _pending_job_lock:
        if _pending_job.get("ready"):
            job = dict(_pending_job)
            _pending_job.clear()
            return jsonify(job)
        return jsonify({"ready": False})


def _start_callback_server():
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    app.run(host=OT2_HOST, port=OT2_PORT, debug=False, use_reloader=False)


# send / wait helpers

def send_to_robot(endpoint: str, payload: dict) -> bool:
    try:
        r = requests.post(
            f"http://{ROBOT_IP}:{ROBOT_PORT}/{endpoint}",
            json=payload, timeout=15,
        )
        if r.status_code == 200:
            print(f"  [OK] -> Robot /{endpoint}")
            return True
        print(f"  [WARN] Robot rejected /{endpoint}: {r.text}")
        return False
    except Exception as e:
        print(f"  [ERROR] Robot unreachable: {e}")
        return False


def _post_experiment_job(round_num: int, experiment_id: str, path_cam: str) -> None:
    """Write job into _pending_job so Jupyter picks it up on its next poll."""
    with _pending_job_lock:
        _pending_job.update({
            "ready":         True,
            "round":         round_num,
            "total_rounds":  TOTAL_ROUNDS,
            "experiment_id": experiment_id,
            "path_cam":      path_cam,
        })
    print(f"  [JOB] Job posted for round {round_num} — Jupyter will pick up on next poll")


def wait_for_robot(event: threading.Event, description: str) -> str:
    print(f"  [WAIT] Robot: {description}...")
    triggered = event.wait(timeout=ROBOT_TIMEOUT)
    event.clear()
    if not triggered:
        print(f"  [ERROR] Robot timeout after {ROBOT_TIMEOUT}s")
        return "timeout"
    return _robot_status.get("status", "unknown")


def wait_for_jupyter(round_num: int) -> str:
    print(f"  [WAIT] Jupyter experiment round {round_num} (takes hours)...")
    triggered = _experiment_done_event.wait(timeout=JUPYTER_TIMEOUT)
    _experiment_done_event.clear()
    if not triggered:
        print(f"  [ERROR] Jupyter timeout after {JUPYTER_TIMEOUT}s")
        send_slack(f"⏱️ OT-2 Round {round_num} TIMED OUT after {JUPYTER_TIMEOUT/3600:.1f} h")
        return "timeout"
    return _jupyter_result.get("status", "unknown")


def check_robot_alive() -> bool:
    try:
        r = requests.get(f"http://{ROBOT_IP}:{ROBOT_PORT}/health", timeout=5)
        print(f"  [OK] Robot reachable  busy={r.json().get('busy', False)}")
        return True
    except Exception as e:
        print(f"  [ERROR] Robot not reachable: {e}")
        return False


# pipeline helpers

def _deep_update(base: dict, overrides: dict) -> dict:
    """Recursively merge overrides into a copy of base."""
    result = copy.deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_update(result[k], v)
        else:
            result[k] = v
    return result


def _resolve_experiment_id(round_num: int) -> str:
    """Use robot-supplied experiment_id if present, otherwise build one."""
    robot_id = _robot_status.get("experiment_id", "").strip()
    if robot_id:
        return robot_id
    return f"{BASE_EXPERIMENT_ID}_round_{round_num:03d}_{datetime.now().strftime('%Y%m%d_%H%M')}"


def _resolve_path_cam(experiment_id: str) -> str:
    """
    Create the experiment output folder and all subfolders before
    any thread starts, so both camera and analysis find them ready.

    Structure:
        BASE_OUTPUT_DIR/
        └── experiment_id/
            ├── mask/           - well segmentation masks
            ├── preestimation/  - pre-estimation data
            └── titration/      - titration data
    """
    path = os.path.join(BASE_OUTPUT_DIR, experiment_id)
    for sub in ["mask", "preestimation", "titration"]:
        os.makedirs(os.path.join(path, sub), exist_ok=True)
    logger.info("Folders created: %s", path)
    return path


# pipeline stages

def _stage_system_config(experiment_id: str, overrides: Optional[dict] = None) -> None:
    """Stage 1 — Build and save OT-2 system config, mirror to SMB."""
    logger.info("[%s] Stage 1 - System config", experiment_id)
    params = _deep_update(SYSTEM_DEFAULTS, overrides or {})
    sh = system_config_h2o2()

    for rack in ("tiprack_1", "tiprack_2", "tiprack_3", "tiprack_4"):
        sh.dict[rack]["type"] = params[rack]["type"]
        sh.dict[rack]["pos"]  = params[rack]["pos"]
        for ax in ("x", "y", "z"):
            sh.dict[rack]["offset"][ax] = params[rack]["offset"][ax]

    for res in ("reservoir_1", "reservoir_2", "reservoir_3", "reservoir_4", "reservoir_5"):
        sh.dict[res]["pos"] = params[res]["pos"]

    for ax in ("x", "y", "z"):
        sh.dict["plate_1"]["offset"][ax] = params["plate_1"]["offset"][ax]

    for pip in ("pipette_1", "pipette_2"):
        sh.dict[pip]["type"]  = params[pip]["type"]
        sh.dict[pip]["mount"] = params[pip]["mount"]

    sh.save_json()
    logger.info("[%s] System config saved.", experiment_id)

    if SMB_PATH:
        try:
            smb_abs = os.path.abspath(SMB_PATH)
            sh2 = sh.load_from_json(smb_abs, SMB_CONFIG_FILE)
            sh2.save_json(smb_abs, "test_h2o2.json")
            logger.info("[%s] Mirrored to SMB: %s", experiment_id, smb_abs)
        except Exception as e:
            logger.warning("[%s] SMB mirror failed: %s", experiment_id, e)


def _stage_transfer_config(experiment_id: str, overrides: Optional[dict] = None) -> None:
    """Stage 2 — Build and save liquid-handling transfer config."""
    logger.info("[%s] Stage 2 - Transfer config", experiment_id)
    colour_sync = {"transfer_3": {
        "params": PARAMS, "boundary": BOUNDARY,
        "larger_than_boundary": LARGER_THAN_BOUNDARY,
    }}
    params = _deep_update(_deep_update(TRANSFER_DEFAULTS, colour_sync), overrides or {})
    tc = transfer_config_h2o2()

    for key in ("transfer_1", "transfer_2"):
        p = params[key]
        tc.dict[key]["tiprack"] = p["tiprack"]
        tc.dict[key]["vol"]     = p["vol"]
        tc.dict[key]["locs"]    = p["locs"]
        tc.dict[key]["blowout"] = p["blowout"]
        tc.dict[key]["mix"]     = p["mix"]

    t3 = params["transfer_3"]
    for field in ("tiprack", "vol", "locs", "mix", "blowout",
                  "params", "boundary", "larger_than_boundary"):
        tc.dict["transfer_3"][field] = t3[field]

    t4 = params["transfer_4"]
    tc.dict["transfer_4"]["tiprack"]    = t4["tiprack"]
    tc.dict["transfer_4"]["vol"]        = t4["vol"]
    tc.dict["transfer_4"]["locs"]       = t4["locs"]
    tc.dict["transfer_4"]["titration"]  = t4.get("titration", [12] * len(t4["locs"][0]))
    tc.dict["transfer_4"]["mix"]["rep"] = t4["mix"]["rep"]
    tc.dict["transfer_4"]["mix"]["vol"] = t4["mix"]["vol"]
    tc.dict["transfer_4"]["blowout"]    = t4["blowout"]
    tc.dict["transfer_4"]["speed"]      = t4["speed"]

    tc.save_json()
    logger.info("[%s] Transfer config saved.", experiment_id)


def _stage_run_protocol(experiment_id: str, path_cam: str, round_num: int) -> None:
    """
    Stage 3 — Start RealSense camera and run protocol.
    Images are saved into path_cam so stages 4+5 find them there.
    """
    logger.info("[%s] Stage 3 - Camera + protocol  round=%s  path=%s",
                experiment_id, round_num, path_cam)
    protocol = protocol_master_h2o2(path_cam)
    protocol.set_realsense(
        frame_interval=FRAME_INTERVAL,
        stop=STOP,
        sensitivity=SENSITIVITY,
    )
    protocol.run()
    logger.info("[%s] Stage 3 - Camera + protocol complete.", experiment_id)


def _stage_signal_analysis(experiment_id: str, path_cam: str) -> None:
    """Stage 4 — Extract colour signal from captured images and plot."""
    logger.info("[%s] Stage 4 - Signal analysis", experiment_id)
    wellsegment_h2o2.analyze_titration(path_cam, PARAMS, vol_step=VOL_STEP)
    plot_titration(path_cam, PARAMS, vol_step=VOL_STEP)
    logger.info("[%s] Stage 4 - Signal analysis complete.", experiment_id)


def _stage_fitting(experiment_id: str, path_cam: str) -> None:
    """Stage 5 — Fit titration curve and save results."""
    logger.info("[%s] Stage 5 - Fitting %s", experiment_id, FIT_METHODS)
    for method in FIT_METHODS:
        readtitration(
            path_cam, PARAMS, LARGER_THAN_BOUNDARY,
            LINEAR_FIRST, BOUNDARY
        ).fit(method)
    logger.info("[%s] Stage 5 - Fitting complete.", experiment_id)


# one round


def _transfer1_locs(round_num: int) -> list:
    """
    Return transfer_1 locs with reservoir_2 column matching the round.
        Round 1 -> A1
        Round 2 -> A2
        Round 3 -> A3
        Round 4 -> A4
    titration_general reads el0 = transfer_el[0] from this config unchanged.
    """
    return [[f"A{round_num}", "A1:A12"]]


def run_experiment(round_num: int) -> bool:
    """
    Execute one full round.

    Sequential first:
        Stage 1 — system config    (fast)
        Stage 2 — transfer config  (fast)

    Then TWO threads run simultaneously:

        Thread A — camera + analysis (this PC):
            Stage 3: camera captures images into path_cam  (minutes)
            Stage 4: signal analysis                       (starts when camera done)
            Stage 5: fitting                               (starts when analysis done)

        Thread B — robot via Jupyter (same PC, different process):
            posts job -> Jupyter polls -> lights OFF
            -> run_opentron_h2o2()  (hours)
            -> lights ON
            -> POST /experiment_done back here

    Main thread waits for BOTH threads to finish.

    Thread A finishes in minutes. Thread B takes hours.
    Analysis and fitting complete long before the robot finishes —
    no wasted time.
    """
    # Resolve once at the top — same id and path used by all stages
    experiment_id = _resolve_experiment_id(round_num)
    path_cam      = _resolve_path_cam(experiment_id)

    print(f"\n  [ROUND {round_num}] id={experiment_id}")
    print(f"  [ROUND {round_num}] path={path_cam}")

    # Stages 1 + 2 — sequential, must complete before threads start
    _stage_system_config(experiment_id)
    _stage_transfer_config(experiment_id, overrides={
        "transfer_1": {"locs": _transfer1_locs(round_num)},
    })

    # Error collectors (lists are thread-safe for append)
    camera_errors  = []
    jupyter_errors = []

    # Thread A: camera -> signal analysis -> fitting
    # All three run in sequence inside this thread, but in parallel
    # with the robot running on Thread B.
    def _thread_camera_and_analysis():
        # Stage 3 — camera
        try:
            _stage_run_protocol(experiment_id, path_cam, round_num)
        except Exception as e:
            camera_errors.append(f"Stage 3 (camera) failed: {e}")
            logger.error("[%s] Thread A - camera error: %s", experiment_id, e)
            return  # cannot analyse without images

        # Stage 4 — signal analysis (images now in path_cam)
        try:
            _stage_signal_analysis(experiment_id, path_cam)
        except Exception as e:
            camera_errors.append(f"Stage 4 (analysis) failed: {e}")
            logger.error("[%s] Thread A - analysis error: %s", experiment_id, e)
            return  # cannot fit without analysis

        # Stage 5 — fitting
        try:
            _stage_fitting(experiment_id, path_cam)
        except Exception as e:
            camera_errors.append(f"Stage 5 (fitting) failed: {e}")
            logger.error("[%s] Thread A - fitting error: %s", experiment_id, e)

    # Thread B: post job to Jupyter and wait for robot to finish
    def _thread_jupyter():
        try:
            _post_experiment_job(round_num, experiment_id, path_cam)
            status = wait_for_jupyter(round_num)
            if status == "timeout":
                jupyter_errors.append("Jupyter timed out")
            elif status != "success":
                jupyter_errors.append(f"Jupyter reported status: {status}")
        except Exception as e:
            jupyter_errors.append(str(e))
            logger.error("[%s] Thread B - Jupyter error: %s", experiment_id, e)

    # Launch both threads at the same moment
    thread_a = threading.Thread(
        target=_thread_camera_and_analysis,
        daemon=True,
        name=f"CameraAnalysis-round{round_num}",
    )
    thread_b = threading.Thread(
        target=_thread_jupyter,
        daemon=True,
        name=f"Jupyter-round{round_num}",
    )

    print(f"\n  [PARALLEL] Thread A (camera -> analysis -> fitting) starting")
    print(f"  [PARALLEL] Thread B (Jupyter / robot) starting")

    thread_a.start()
    thread_b.start()

    # Wait for both to finish before moving to next round
    thread_a.join()
    logger.info("[%s] Thread A (camera + analysis + fitting) done.", experiment_id)

    thread_b.join()
    logger.info("[%s] Thread B (Jupyter / robot) done.", experiment_id)

    # Report errors
    if camera_errors:
        print(f"  [WARN] Camera/analysis errors in round {round_num}:")
        for err in camera_errors:
            print(f"         {err}")

    if jupyter_errors:
        print(f"  [ERROR] Robot/Jupyter errors in round {round_num}:")
        for err in jupyter_errors:
            print(f"         {err}")
        return False  # robot failure is fatal — abort the series

    print(f"  [DONE] Round {round_num} complete")
    return True


# main loop

def run():
    print("\n" + "=" * 55)
    print(f"  OT-2 H2O2 CONTROLLER  -  {TOTAL_ROUNDS} rounds")
    print(f"  Robot    : {ROBOT_IP}:{ROBOT_PORT}")
    print(f"  Listening: port {OT2_PORT}  (Robot + Jupyter callbacks)")
    print("=" * 55)

    # Start Flask callback server in background thread
    threading.Thread(target=_start_callback_server, daemon=True).start()
    time.sleep(1.0)
    print(f"[OK] Callback server on port {OT2_PORT}\n")

    # Verify robot is reachable before starting
    print("Checking robot...")
    if not check_robot_alive():
        print("[ERROR] Robot not reachable. Is robot_server.py running?")
        return

    print("[OK] Starting — Jupyter will poll this server for jobs\n")

    # Main experiment loop
    for round_num in range(1, TOTAL_ROUNDS + 1):
        print(f"\n{'='*55}")
        print(f"  ROUND {round_num} of {TOTAL_ROUNDS}")
        print(f"{'='*55}")

        # Tell robot to load racks for this round
        print(f"\n[SEND] -> Robot: prepare_racks  round={round_num}")
        if not send_to_robot("prepare_racks", {
            "round": round_num, "total_rounds": TOTAL_ROUNDS,
        }):
            print("[ERROR] Could not reach robot — aborting.")
            return

        # Wait for robot to finish loading racks
        status = wait_for_robot(_racks_ready_event, f"round {round_num} rack prep")
        print(f"  Robot status: {status}")
        if status == "timeout":
            print("[ERROR] Robot timed out — aborting.")
            return

        # Run the full pipeline for this round
        if not run_experiment(round_num):
            print("[ERROR] Experiment failed — aborting series.")
            send_slack(f"🔴 OT-2 experiment ABORTED at round {round_num}. Series stopped.")
            return

        # Next loop iteration sends prepare_racks for round N+1,
        # which is the implicit "done, swap racks" signal to the robot.

    # All rounds done — ask robot to clean up
    print(f"\n{'='*55}")
    print(f"  ALL ROUNDS DONE - sending cleanup")
    print(f"{'='*55}")
    send_slack(f"✅ OT-2 experiment COMPLETE — all {TOTAL_ROUNDS} rounds finished.", mention=False)

    if send_to_robot("cleanup_racks", {"total_rounds": TOTAL_ROUNDS}):
        status = wait_for_robot(_cleanup_done_event, "cleanup")
        print(f"  Cleanup status: {status}")
    else:
        print("  [ERROR] Could not send cleanup — dispose manually.")

    print("\n" + "=" * 55)
    print("  SERIES COMPLETE")
    print("=" * 55)


if __name__ == "__main__":
    run()
