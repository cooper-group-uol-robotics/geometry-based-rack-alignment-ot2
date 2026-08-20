import signal
signal.signal(signal.SIGPIPE, signal.SIG_IGN)
# ot2_experiment_server.py
# Runs directly on the OT-2 terminal — NOT inside Jupyter.
#
# How to run (on the OT-2 via SSH):
#   screen -S experiment
#   python ot2_experiment_server.py
#   Ctrl+A then D   <- detach (keeps running if SSH drops)
#   screen -r experiment  <- reattach later
#
# CHANGES FROM PREVIOUS VERSION:
#   [FIX-1] safe_home() now uses the OT-2 HTTP /robot/home endpoint
#           instead of calling opentrons.execute.get_protocol_api()
#           a second time. Opening a new ProtocolContext in the same
#           Python process shares the hardware-controller singleton
#           with the previous context. By the 3rd invocation (end of
#           round 1 + start of round 2) the motion driver's state
#           drifts and the first motion command of round 2
#           (right.pick_up_tip on camera_rack inside trigger_cam)
#           hangs silently. Using HTTP to home avoids creating the
#           second context entirely.
#   [FIX-2] run_opentron_h2o2(round_num=round_num) is now passed
#           the round so tiprack_4 (slot 11) pickups can be shifted
#           by 3 columns per round.

import time
import requests
from time import time as now

from utils.titration_protocol import run_opentron_h2o2

# config

import os

# The controller PC, reachable from the OT-2 over the direct ethernet link.
CONTROLLER_HOST = os.environ.get("CONTROLLER_HOST", "controller-pc.local")
CONTROLLER_PORT = int(os.environ.get("CONTROLLER_PORT", "5000"))

# The OT-2's own HTTP API, used to home the gantry between rounds.
OPENTRONS_IP = os.environ.get("OPENTRONS_IP", "127.0.0.1")
OPENTRONS_HEADERS = {
    "Opentrons-Version": "2",
    "Content-Type": "application/json",
}

TOTAL_ROUNDS  = 4
POLL_INTERVAL = 3   # seconds between polls

# lights control

def set_lights(on: bool) -> None:
    """Turn OT-2 lights on or off via the Opentrons HTTP API."""
    try:
        r = requests.post(
            f"http://{OPENTRONS_IP}:31950/robot/lights",
            headers=OPENTRONS_HEADERS,
            json={"on": on},
        )
        print(f"  [LIGHTS] {'ON' if on else 'OFF'}  status={r.status_code}")
    except Exception as e:
        print(f"  [LIGHTS] ERROR: {e}")


# SAFE HOMING  (HTTP-BASED — see [FIX-1] above)

def safe_home() -> None:
    """
    Home the OT-2 via the HTTP /robot/home endpoint.

    CRITICAL: Do NOT create a new ProtocolContext here (do NOT call
    opentrons.execute.get_protocol_api). A second context in the same
    process corrupts hardware state and the next round's first
    pick_up_tip will hang silently. HTTP homing talks directly to the
    robot-server and leaves the motion driver state consistent.
    """
    try:
        print("  [HOME] Homing OT-2 via HTTP...")
        r = requests.post(
            f"http://{OPENTRONS_IP}:31950/robot/home",
            headers=OPENTRONS_HEADERS,
            json={"target": "robot"},
            timeout=120,
        )
        print(f"  [HOME] Homed via HTTP  status={r.status_code}")
    except Exception as e:
        print(f"  [HOME] WARNING - homing failed: {e}")


# controller communication

def poll_for_start() -> dict:
    """
    Poll controller until it sends ready=True.
    Blocks until the controller has finished stages 1+2 and posted a job.
    """
    print("  [POLL] Waiting for controller start signal...")
    while True:
        try:
            r = requests.get(
                f"http://{CONTROLLER_HOST}:{CONTROLLER_PORT}/get_experiment_request",
            )
            data = r.json()
            if data.get("ready"):
                print(f"  [POLL] Start received  round={data.get('round')}")
                return data
        except Exception as e:
            print(f"  [POLL] Controller not reachable yet: {e}")
        time.sleep(POLL_INTERVAL)


def notify_controller_done(round_num: int, status: str, error_info: str = "") -> None:
    """POST /experiment_done to the VS Code controller."""
    try:
        r = requests.post(
            f"http://{CONTROLLER_HOST}:{CONTROLLER_PORT}/experiment_done",
            json={
                "round": round_num,
                "status": status,
                "error": error_info,          # <-- ADD
            },
        )
        print(f"  [NOTIFY] Controller notified  round={round_num}  status={status}  http={r.status_code}")
    except Exception as e:
        print(f"  [NOTIFY] ERROR - could not reach controller: {e}")


def check_controller_alive() -> bool:
    try:
        r = requests.get(
            f"http://{CONTROLLER_HOST}:{CONTROLLER_PORT}/health",
        )
        print(f"  [OK] Controller reachable  status={r.json().get('status')}")
        return True
    except Exception as e:
        print(f"  [ERROR] Controller not reachable: {e}")
        return False


# one experiment run

def run_one_experiment(round_num: int, experiment_id: str, path_cam: str) -> str:
    status = "success"
    error_info = ""          # <-- ADD

    try:
        print(f"\n  [LIGHTS] OFF - robot swap complete, starting experiment round {round_num}")
        set_lights(False)

        print(f"  [RUN] run_opentron_h2o2(round_num={round_num}) starting...")
        t0 = now()
        run_opentron_h2o2(round_num=round_num)
        print(f"  [RUN] Done  elapsed={now()-t0:.1f}s")

    except Exception as e:
        error_info = f"{type(e).__name__}: {e}"   # <-- ADD
        print(f"  [ERROR] Experiment round {round_num} failed: {error_info}")
        status = "failed"

    finally:
        safe_home()
        print(f"  [LIGHTS] ON - round {round_num} finished")
        set_lights(True)
        notify_controller_done(round_num, status, error_info)   # <-- ADD arg

    return status


# main loop

def run():
    print("\n" + "=" * 55)
    print(f"  JUPYTER OT-2 SERVER")
    print(f"  Controller : {CONTROLLER_HOST}:{CONTROLLER_PORT}")
    print(f"  OT-2 IP    : {OPENTRONS_IP}")
    print(f"  Total rounds: {TOTAL_ROUNDS}")
    print("=" * 55 + "\n")

    # Turn lights ON immediately at startup.
    # They must be ON during robot rack swapping — for ALL rounds including round 1.
    # Lights only go OFF inside run_one_experiment() after poll_for_start() returns,
    # meaning the robot has finished swapping and the experiment is about to begin.
    print("  [LIGHTS] Turning ON at startup (will stay on during robot swap)")
    set_lights(True)

    # Wait until controller is up
    print("Checking controller is running...")
    while not check_controller_alive():
        print("  Retrying in 5 seconds...")
        time.sleep(5)

    # Main loop - one iteration per round
    for round_num in range(1, TOTAL_ROUNDS + 1):
        print(f"\n{'='*55}")
        print(f"  ROUND {round_num} of {TOTAL_ROUNDS}")
        print(f"{'='*55}")

        try:
            job           = poll_for_start()
            experiment_id = job.get("experiment_id", f"round_{round_num}")
            path_cam      = job.get("path_cam", "")

            print(f"  experiment_id : {experiment_id}")
            print(f"  path_cam      : {path_cam}")

            status = run_one_experiment(round_num, experiment_id, path_cam)
            print(f"  [ROUND {round_num}] finished with status: {status}")

        except Exception as e:
            print(f"  [ERROR] Unexpected error in round {round_num}: {type(e).__name__}: {e}")
            print(f"  [RECOVER] Homing and continuing to next round...")
            safe_home()
            set_lights(True)

    print("\n" + "=" * 55)
    print("  ALL ROUNDS COMPLETE")
    print("=" * 55)


# run

run()