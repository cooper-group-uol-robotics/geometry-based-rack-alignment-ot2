"""
Rack exchange server.

This is the entry point on the robot PC. It exposes a small HTTP API that the
OT-2 controller calls between experiments, and it runs the physical exchange:
take the five used items out of the deck, put them back on the trolley, and
load the next set.

    POST /prepare_racks   load the labware for the requested round
    POST /cleanup_racks   clear the deck at the end of a full run
    GET  /health          liveness and busy flag

Deck slots and their positions on the trolley:

    300 ul tip rack   slot 4   trolley row1_2  (tall, spans rows 1 and 2)
    20 ul tip rack 1  slot 6   trolley row1
    20 ul tip rack 2  slot 1   trolley row2
    reservoir         slot 2   trolley row3 position 5  (bottom of the stack)
    PCR plate         slot 5   trolley row3 position 3  (sits on the reservoir)

The trolley has four columns, one per round of a full run. Round r collects
fresh labware from column r and returns the used labware to column r-1.

Ordering matters in two places. The reservoir goes into row 3 before the PCR
plate because the plate stacks on top of it. And each back-row deck slot is
loaded before its paired front-row slot, so front-row labware is never in the
way of the target-slot edge while a back-row slot is being aligned.
"""

import logging
import os
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import panda_py
import requests
from flask import Flask, jsonify, request
from panda_py import libfranka

from config import (
    FRANKA_HOSTNAME,
    OT2_CONTROLLER_HOST, OT2_CONTROLLER_PORT,
    RACK_SERVER_HOST, RACK_SERVER_PORT,
    VIDEO_DIR,
)
from control.holding_area import (
    describe_holding_pos,
    get_approach_sequence,
    get_depart_sequence,
    get_row1_2_approach,
    get_row1_2_depart,
    holding_area_top,
)
from control.slot_localisation import (
    detect_slot_pose_only,
    initialize_camera,
    pick_rack_and_get_pose,
)
from control.two_stage_alignment import place_rack_with_alignment

# experiment configuration

# One full run is four OT-2 experiments, one per trolley column.
TOTAL_ROUNDS = 4

# Set True only when the round 1 labware has already been placed by hand and
# you want to skip straight to the swap rounds. Leave False for a normal run.
SKIP_INITIAL_POPULATION = False

DECK_LAYOUT = {
    "racks": [
        {"ot2_slot": 4, "type": "tip_rack_300"},
        {"ot2_slot": 6, "type": "tip_rack_20_1"},
        {"ot2_slot": 1, "type": "tip_rack_20_2"},
        {"ot2_slot": 2, "type": "reservoir"},
        {"ot2_slot": 5, "type": "pcr_plate"},
    ]
}

# Trolley position and grasp height for each item. The 300 ul rack has no
# numbered position because it uses the taller row1_2 path.
RACK_HOLDING_MAP = {
    "tip_rack_300":  {"grasp_z": 0.194},
    "tip_rack_20_1": {"dispose_pos": 1, "pick_pos": 1, "grasp_z": 0.13},
    "tip_rack_20_2": {"dispose_pos": 2, "pick_pos": 2, "grasp_z": 0.13},
    "reservoir":     {"dispose_pos": 5, "pick_pos": 5, "grasp_z": 0.13},
    "pcr_plate":     {"dispose_pos": 3, "pick_pos": 3, "grasp_z": 0.172},
}

# Order used when populating an empty deck.
DISPOSE_ORDER = [
    "tip_rack_300",
    "tip_rack_20_1",
    "tip_rack_20_2",
    "pcr_plate",
    "reservoir",
]

# joint waypoints
# Taught for this robot, trolley and OT-2 arrangement. Re-teach them before
# running on a different cell.

Q_INSIDE_OT2 = [0.37192881217326546, -0.030705216997402734, -0.2716641324818431,
                -2.0949646771315544, -0.034720237692213815, 2.0847736915482415,
                0.9078737968661719]
Q_HOME = [0.30118058936092557, -0.40354533820821703, -0.2691325556353519,
          -2.471329832518603, -0.12087321033080417, 2.0815061014019873,
          0.8945264473489452]
Q_TRANSIT_1 = [1.2962388108289895, -0.423696338266419, -0.21616385655026685,
               -2.4893764171228088, -0.1032852503393986, 2.0723057477209297,
               0.8845544658237441]
Q_TRANSIT_2 = [1.689780834346346, 0.0004126022013070756, -0.2965051595307233,
               -2.1311175655548587, -0.032048516422510144, 2.1865118439169673,
               0.6270695178338974]
Q_EDGE_DETECT = [1.4006742890274315, -0.1514207594977612, -0.2159437912895493,
                 -2.61561258843786, -0.043219574242830266, 2.488274165842268,
                 0.43302973414046897]
Q_APPROACH_1 = [1.1573791367296586, -0.39041802567348144, -0.3089278575743438,
                -2.390232745823565, -0.13645343869924545, 2.0402820063167146,
                0.728103888279034]
Q_APPROACH_2 = [0.6679027054010853, -0.4075959401363569, -0.4947976241591466,
                -2.432653851492363, -0.20401544687805248, 2.1035049979482388,
                1.1073912424312695]

# Gripper widths: open enough to clear a rack, and closed onto one.
GRIPPER_OPEN_M = 0.062
GRIPPER_CLEAR_M = 0.08
GRIPPER_RELEASE_M = 0.0555
GRASP_PARAMS = (0.053, 0.01, 1.0, 0.025, 0.025)


# column helpers

def get_columns_for_round(round_num):
    """
    Return (dispose_column, pick_column, is_initial) for a round.

    Round 1 starts with an empty deck so there is nothing to dispose of.
    """
    is_initial = round_num == 1
    pick_col = chr(ord("a") + round_num - 1)
    dispose_col = None if is_initial else chr(ord("a") + round_num - 2)
    return dispose_col, pick_col, is_initial


def get_dispose_col_for_cleanup(total_rounds):
    """Column the final set of used labware is returned to."""
    return chr(ord("a") + total_rounds - 1)


# robot helpers

def reconnect():
    """
    Open a fresh connection to the arm and gripper.

    The Franka interface is reconnected before each phase rather than kept
    open, because a long unattended run otherwise accumulates control errors
    that are awkward to recover from mid-sequence.
    """
    panda = panda_py.Panda(FRANKA_HOSTNAME)
    panda.set_default_behavior()
    gripper = libfranka.Gripper(FRANKA_HOSTNAME)
    return panda, gripper


def move_through(panda, waypoints, speed_factor=0.05):
    """Move through a list of joint waypoints, recovering after each."""
    for q in waypoints:
        panda = panda_py.Panda(FRANKA_HOSTNAME)
        panda.move_to_joint_position(q, speed_factor=speed_factor)
        panda.recover()
        time.sleep(0.3)


def enter_ot2(panda):
    panda.move_to_joint_position(Q_INSIDE_OT2, speed_factor=0.03)
    panda.recover()
    time.sleep(0.3)


def navigate_into_ot2_empty(panda):
    """Full entry path with an empty gripper."""
    panda = panda_py.Panda(FRANKA_HOSTNAME)
    panda.set_default_behavior()
    for q in (Q_EDGE_DETECT, Q_APPROACH_1, Q_APPROACH_2, Q_INSIDE_OT2):
        panda.move_to_joint_position(q, speed_factor=0.05)
        panda.recover()
        time.sleep(0.2)


def navigate_into_ot2_empty_short(panda):
    """Short entry path used when the arm is already near the opening."""
    panda = panda_py.Panda(FRANKA_HOSTNAME)
    panda.set_default_behavior()
    for q in (Q_APPROACH_2, Q_INSIDE_OT2):
        panda.move_to_joint_position(q, speed_factor=0.05)
        panda.recover()
        time.sleep(0.2)


def exit_ot2(panda):
    """Leave the deck and return to home."""
    panda = panda_py.Panda(FRANKA_HOSTNAME)
    panda.move_to_joint_position(Q_INSIDE_OT2, speed_factor=0.03)
    panda.recover()
    time.sleep(0.3)
    panda.move_to_joint_position(Q_HOME, speed_factor=0.03)
    panda.recover()
    time.sleep(0.3)


def clear_ot2_opening(panda):
    """Back out to the deck entry pose without going all the way home."""
    panda = panda_py.Panda(FRANKA_HOSTNAME)
    panda.move_to_joint_position(Q_INSIDE_OT2, speed_factor=0.03)
    panda.recover()
    time.sleep(0.3)


def transit_to_holding_area(panda):
    """Home to the pose above the trolley."""
    panda = panda_py.Panda(FRANKA_HOSTNAME)
    panda.recover()
    move_through(panda, [Q_TRANSIT_1, Q_TRANSIT_2], speed_factor=0.05)


def return_from_holding_to_home(panda, holding_pos):
    """
    Come back from a trolley position to home.

    Rows 1 and 2 sit behind row 3, so the arm steps back out over the row 3
    hover pose rather than retracting straight.
    """
    col = holding_pos[0]
    pos = int(holding_pos[1])
    top_row3 = holding_area_top(f"{col}3")
    top_row2 = holding_area_top(f"{col}2")

    if pos == 1:
        move_through(panda, [top_row2, top_row3], speed_factor=0.05)
    elif pos == 2:
        move_through(panda, [top_row3], speed_factor=0.05)
    # Positions 3 to 5 are already at the row 3 level.

    move_through(panda, [Q_TRANSIT_2, Q_TRANSIT_1], speed_factor=0.05)
    panda = panda_py.Panda(FRANKA_HOSTNAME)
    panda.move_to_joint_position(Q_HOME, speed_factor=0.03)
    panda.recover()
    time.sleep(0.3)


def return_from_transit2_to_home(panda):
    """Come home from the trolley hover pose."""
    move_through(panda, [Q_TRANSIT_1], speed_factor=0.05)
    panda = panda_py.Panda(FRANKA_HOSTNAME)
    panda.move_to_joint_position(Q_HOME, speed_factor=0.03)
    panda.recover()
    time.sleep(0.3)


# trolley row1_2 (the tall 300 ul tip rack)
# This rack is tall enough to span rows 1 and 2, so it has its own approach
# instead of a numbered position. Both pick and dispose start and end at
# Q_TRANSIT_2.

def dispose_to_row1_2_pos(panda, gripper, col):
    move_through(panda, get_row1_2_approach(col), speed_factor=0.05)
    gripper.move(GRIPPER_OPEN_M, 0.2)
    time.sleep(1.5)
    # Skip the bottom waypoint on the way out, the rack is already released.
    move_through(panda, get_row1_2_depart(col)[1:], speed_factor=0.05)
    move_through(panda, [Q_TRANSIT_2], speed_factor=0.05)


def pick_from_row1_2_pos(panda, gripper, col, grasp_z=0.13):
    gripper.move(GRIPPER_CLEAR_M, 0.2)
    time.sleep(1.0)
    move_through(panda, get_row1_2_approach(col), speed_factor=0.05)

    panda_local = panda_py.Panda(FRANKA_HOSTNAME)
    pos = panda_local.get_position().copy()
    pos[2] = grasp_z
    panda_local.move_to_pose(pos, panda_local.get_orientation(), speed_factor=0.02)

    gripper.grasp(*GRASP_PARAMS)
    time.sleep(1.5)
    move_through(panda, get_row1_2_depart(col)[1:], speed_factor=0.05)
    move_through(panda, [Q_TRANSIT_2], speed_factor=0.05)


# trolley numbered positions

def _approach_stepping(holding_pos):
    """Hover waypoints to reach a position without clipping the rows in front."""
    col = holding_pos[0]
    pos = int(holding_pos[1])
    t3 = holding_area_top(f"{col}3")
    t2 = holding_area_top(f"{col}2")
    t1 = holding_area_top(f"{col}1")

    if pos == 1:
        return [t3, t2, t1]
    if pos == 2:
        return [t3, t2]
    return [t3]


def _return_stepping(holding_pos):
    """Hover waypoints for the way back out."""
    col = holding_pos[0]
    pos = int(holding_pos[1])
    t3 = holding_area_top(f"{col}3")
    t2 = holding_area_top(f"{col}2")

    if pos == 1:
        return [t2, t3]
    if pos == 2:
        return [t3]
    return []


def dispose_to_holding_pos(panda, gripper, holding_pos):
    print(f"  returning to {describe_holding_pos(holding_pos)}")
    pre = _approach_stepping(holding_pos)[:-1]
    if pre:
        move_through(panda, pre, speed_factor=0.05)
    move_through(panda, get_approach_sequence(holding_pos), speed_factor=0.05)
    gripper.move(GRIPPER_OPEN_M, 0.2)
    time.sleep(1.5)
    move_through(panda, get_depart_sequence(holding_pos)[1:], speed_factor=0.05)


def pick_from_holding_pos(panda, gripper, holding_pos, grasp_z=0.132):
    print(f"  collecting from {describe_holding_pos(holding_pos)}")
    gripper.move(GRIPPER_OPEN_M, 0.2)
    time.sleep(1.0)
    pre = _approach_stepping(holding_pos)[:-1]
    if pre:
        move_through(panda, pre, speed_factor=0.05)
    move_through(panda, get_approach_sequence(holding_pos), speed_factor=0.05)

    panda_local = panda_py.Panda(FRANKA_HOSTNAME)
    pos = panda_local.get_position().copy()
    pos[2] = grasp_z
    panda_local.move_to_pose(pos, panda_local.get_orientation(), speed_factor=0.02)

    gripper.grasp(*GRASP_PARAMS)
    time.sleep(1.5)
    move_through(panda, get_depart_sequence(holding_pos)[1:], speed_factor=0.05)

    ret = _return_stepping(holding_pos)
    if ret:
        move_through(panda, ret, speed_factor=0.05)


# video recording

def start_recording(pipeline, label, timestamp):
    """Record the trolley moves, which happen out of the camera's working use."""
    os.makedirs(VIDEO_DIR, exist_ok=True)
    path = os.path.join(VIDEO_DIR, f"swap_{label}_{timestamp}.avi")
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(path, fourcc, 30.0, (1920, 1080))
    stop = threading.Event()

    def record():
        while not stop.is_set():
            try:
                frame = pipeline.wait_for_frames().get_color_frame()
                if frame:
                    writer.write(np.asanyarray(frame.get_data()))
            except Exception:
                pass

    thread = threading.Thread(target=record)
    thread.start()
    return stop, thread, writer, path


def stop_recording(stop, thread, writer, path):
    stop.set()
    thread.join()
    writer.release()
    print(f"  video saved: {path}")


# placement

def run_placement(panda, gripper, slot_pose, pipeline, slot_label):
    """
    Carry a held rack to its slot and insert it.

    The camera is restarted first: the pipeline has been streaming through the
    trolley moves and the alignment pass needs a clean stream.
    """
    panda = panda_py.Panda(FRANKA_HOSTNAME)
    panda.set_default_behavior()
    panda.move_to_joint_position(Q_EDGE_DETECT, speed_factor=0.02)

    pipeline.stop()
    time.sleep(0.5)
    panda, gripper = reconnect()
    pipeline = initialize_camera()

    success = place_rack_with_alignment(panda, gripper, slot_pose,
                                        pipeline, slot_label)
    return success, pipeline


# task building

def build_swap_tasks(racks, pick_col, dispose_col=None):
    """Turn the deck layout into an ordered task list for one round."""
    ordered = []
    used = []
    for rack_type in DISPOSE_ORDER:
        for rack in racks:
            if rack["type"] == rack_type and rack["ot2_slot"] not in used:
                ordered.append(rack)
                used.append(rack["ot2_slot"])
                break

    tasks = []
    for rack in ordered:
        rack_key = rack["type"]
        mapping = RACK_HOLDING_MAP[rack_key]
        is_300 = rack_key == "tip_rack_300"
        tasks.append({
            "ot2_slot": rack["ot2_slot"],
            "rack_type": rack["type"],
            "rack_key": rack_key,
            "dispose_holding": (None if (is_300 or dispose_col is None)
                                else f"{dispose_col}{mapping['dispose_pos']}"),
            "pick_holding": (None if is_300
                             else f"{pick_col}{mapping['pick_pos']}"),
            "grasp_z": mapping["grasp_z"],
        })
    return tasks


# round 1: populate an empty deck

def run_initial_population(tasks, pick_col, pipeline, timestamp):
    """Locate each slot and load a fresh item into it. Nothing to remove."""
    for task in tasks:
        slot_label = f"slot {task['ot2_slot']}"
        rack_key = task["rack_key"]
        pick_pos = task["pick_holding"]

        print(f"\n--- initial population: {rack_key} into {slot_label} ---")

        panda, gripper = reconnect()
        gripper.move(GRIPPER_RELEASE_M, 0.1)
        enter_ot2(panda)
        try:
            slot_pose, _ = detect_slot_pose_only(panda, pipeline, slot_label,
                                                 save_video=True,
                                                 video_dir=VIDEO_DIR)
        except Exception as exc:
            print(f"  could not locate {slot_label}: {exc}")
            exit_ot2(panda)
            continue
        exit_ot2(panda)

        panda, gripper = reconnect()
        transit_to_holding_area(panda)

        rec = start_recording(pipeline, f"init_{slot_label}_{rack_key}", timestamp)
        try:
            if rack_key == "tip_rack_300":
                pick_from_row1_2_pos(panda, gripper, pick_col,
                                     grasp_z=task["grasp_z"])
            else:
                pick_from_holding_pos(panda, gripper, pick_pos,
                                      grasp_z=task["grasp_z"])
        finally:
            stop_recording(*rec)

        success, pipeline = run_placement(panda, gripper, slot_pose,
                                          pipeline, slot_label)
        clear_ot2_opening(panda)
        print(f"  {rack_key} into {slot_label}: "
              f"{'confirmed' if success else 'NOT confirmed'}")

    return pipeline


# rounds 2 to 4: swap all five items

def handle_5rack_swap(tip300_task, tip20_1_task, tip20_2_task,
                      reservoir_task, pcr_task,
                      panda, gripper, pipeline, timestamp,
                      dispose_col, pick_col):
    """
    Exchange all five items.

    Interleaved deliberately: the trolley position a fresh item comes from is
    only free once the used item has been returned to it, so each trip out to
    the trolley does one disposal and one collection where possible. That
    halves the number of transits compared with clearing the deck first.

    Steps:
      1  return the 20 ul rack 1, come back empty
      2  return the 20 ul rack 2, come back empty
      3  return the 300 ul rack, collect a fresh one, insert it
      4  return the reservoir, collect a fresh 20 ul rack 1, insert it
      5  return the PCR plate, collect a fresh 20 ul rack 2, insert it
      6  collect a fresh PCR plate, insert it
      7  collect a fresh reservoir, insert it
    """
    slot_300 = f"slot {tip300_task['ot2_slot']}"
    slot_20_1 = f"slot {tip20_1_task['ot2_slot']}"
    slot_20_2 = f"slot {tip20_2_task['ot2_slot']}"
    slot_res = f"slot {reservoir_task['ot2_slot']}"
    slot_pcr = f"slot {pcr_task['ot2_slot']}"

    # Step 1: return the first 20 ul rack.
    print(f"\n[swap 1/7] {slot_20_1} to {dispose_col}1")
    panda, gripper = reconnect()
    gripper.move(GRIPPER_RELEASE_M, 0.1)
    enter_ot2(panda)
    tip20_1_slot_pose, _ = pick_rack_and_get_pose(
        panda, gripper, pipeline, slot_20_1,
        save_video=True, video_dir=VIDEO_DIR)
    exit_ot2(panda)

    panda, gripper = reconnect()
    transit_to_holding_area(panda)
    rec = start_recording(pipeline, f"tip20_1_dispose_{slot_20_1}", timestamp)
    try:
        dispose_to_holding_pos(panda, gripper, f"{dispose_col}1")
    finally:
        stop_recording(*rec)
    return_from_holding_to_home(panda, f"{dispose_col}1")

    # Step 2: return the second 20 ul rack.
    print(f"\n[swap 2/7] {slot_20_2} to {dispose_col}2")
    panda, gripper = reconnect()
    gripper.move(GRIPPER_RELEASE_M, 0.1)
    enter_ot2(panda)
    tip20_2_slot_pose, _ = pick_rack_and_get_pose(
        panda, gripper, pipeline, slot_20_2,
        save_video=True, video_dir=VIDEO_DIR)
    exit_ot2(panda)

    panda, gripper = reconnect()
    transit_to_holding_area(panda)
    rec = start_recording(pipeline, f"tip20_2_dispose_{slot_20_2}", timestamp)
    try:
        dispose_to_holding_pos(panda, gripper, f"{dispose_col}2")
    finally:
        stop_recording(*rec)
    return_from_holding_to_home(panda, f"{dispose_col}2")

    # Step 3: swap the 300 ul rack in one trip.
    print(f"\n[swap 3/7] {slot_300}: return to {dispose_col}, collect from {pick_col}")
    panda, gripper = reconnect()
    gripper.move(GRIPPER_RELEASE_M, 0.1)
    enter_ot2(panda)
    tip300_slot_pose, _ = pick_rack_and_get_pose(
        panda, gripper, pipeline, slot_300,
        save_video=True, video_dir=VIDEO_DIR)
    exit_ot2(panda)

    panda, gripper = reconnect()
    transit_to_holding_area(panda)
    rec = start_recording(pipeline, f"tip300_swap_{slot_300}", timestamp)
    try:
        dispose_to_row1_2_pos(panda, gripper, dispose_col)
        pick_from_row1_2_pos(panda, gripper, pick_col,
                             grasp_z=tip300_task["grasp_z"])
    finally:
        stop_recording(*rec)

    success, pipeline = run_placement(panda, gripper, tip300_slot_pose,
                                      pipeline, slot_300)
    clear_ot2_opening(panda)
    print(f"  300 ul into {slot_300}: {'confirmed' if success else 'NOT confirmed'}")

    # Step 4: return the reservoir, collect the fresh 20 ul rack 1.
    print(f"\n[swap 4/7] {slot_res} to {dispose_col}5, fresh 20 ul into {slot_20_1}")
    panda, gripper = reconnect()
    gripper.move(GRIPPER_RELEASE_M, 0.1)
    enter_ot2(panda)
    reservoir_slot_pose, _ = pick_rack_and_get_pose(
        panda, gripper, pipeline, slot_res,
        save_video=True, video_dir=VIDEO_DIR)
    exit_ot2(panda)

    panda, gripper = reconnect()
    transit_to_holding_area(panda)
    rec = start_recording(pipeline, f"res_dispose_tip20_1_pick_{slot_res}", timestamp)
    try:
        dispose_to_holding_pos(panda, gripper, f"{dispose_col}5")
        pick_from_holding_pos(panda, gripper, f"{pick_col}1",
                              grasp_z=tip20_1_task["grasp_z"])
    finally:
        stop_recording(*rec)

    success, pipeline = run_placement(panda, gripper, tip20_1_slot_pose,
                                      pipeline, slot_20_1)
    clear_ot2_opening(panda)
    print(f"  20 ul 1 into {slot_20_1}: {'confirmed' if success else 'NOT confirmed'}")

    # Step 5: return the PCR plate, collect the fresh 20 ul rack 2.
    print(f"\n[swap 5/7] {slot_pcr} to {dispose_col}3, fresh 20 ul into {slot_20_2}")
    panda, gripper = reconnect()
    gripper.move(GRIPPER_RELEASE_M, 0.1)
    pcr_slot_pose, _ = pick_rack_and_get_pose(
        panda, gripper, pipeline, slot_pcr,
        save_video=True, video_dir=VIDEO_DIR)
    exit_ot2(panda)

    panda, gripper = reconnect()
    transit_to_holding_area(panda)
    rec = start_recording(pipeline, f"pcr_dispose_tip20_2_pick_{slot_pcr}", timestamp)
    try:
        dispose_to_holding_pos(panda, gripper, f"{dispose_col}3")
        pick_from_holding_pos(panda, gripper, f"{pick_col}2",
                              grasp_z=tip20_2_task["grasp_z"])
    finally:
        stop_recording(*rec)

    success, pipeline = run_placement(panda, gripper, tip20_2_slot_pose,
                                      pipeline, slot_20_2)
    clear_ot2_opening(panda)
    print(f"  20 ul 2 into {slot_20_2}: {'confirmed' if success else 'NOT confirmed'}")

    # Step 6: fresh PCR plate. It sits on top of the reservoir on the trolley,
    # so it has to come off before the reservoir underneath it.
    print(f"\n[swap 6/7] fresh PCR plate into {slot_pcr}")
    panda, gripper = reconnect()
    transit_to_holding_area(panda)
    rec = start_recording(pipeline, f"pcr_pick_{slot_pcr}", timestamp)
    try:
        pick_from_holding_pos(panda, gripper, f"{pick_col}3",
                              grasp_z=pcr_task["grasp_z"])
    finally:
        stop_recording(*rec)

    success, pipeline = run_placement(panda, gripper, pcr_slot_pose,
                                      pipeline, slot_pcr)
    clear_ot2_opening(panda)
    print(f"  PCR plate into {slot_pcr}: {'confirmed' if success else 'NOT confirmed'}")

    # Step 7: fresh reservoir.
    print(f"\n[swap 7/7] fresh reservoir into {slot_res}")
    panda, gripper = reconnect()
    transit_to_holding_area(panda)
    rec = start_recording(pipeline, f"res_pick_{slot_res}", timestamp)
    try:
        pick_from_holding_pos(panda, gripper, f"{pick_col}5",
                              grasp_z=reservoir_task["grasp_z"])
    finally:
        stop_recording(*rec)

    success, pipeline = run_placement(panda, gripper, reservoir_slot_pose,
                                      pipeline, slot_res)
    clear_ot2_opening(panda)
    print(f"  reservoir into {slot_res}: {'confirmed' if success else 'NOT confirmed'}")

    return pipeline


# end of run: clear the deck

def run_final_disposal(dispose_col, pipeline):
    """
    Empty the deck at the end of a full run, without loading anything.

    Order follows the trolley stacking: the two 20 ul racks and the 300 ul
    rack go to their own positions, then the reservoir into the bottom of
    row 3, then the PCR plate on top of it.
    """
    print(f"\n=== final disposal into column {dispose_col.upper()} ===")

    tasks = build_swap_tasks(DECK_LAYOUT["racks"], pick_col="x",
                             dispose_col=dispose_col)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    by_key = {t["rack_key"]: t for t in tasks}

    _final_dispose_one(by_key["tip_rack_20_1"], f"{dispose_col}1", pipeline, timestamp)
    _final_dispose_one(by_key["tip_rack_20_2"], f"{dispose_col}2", pipeline, timestamp)

    # The 300 ul rack uses the taller row1_2 path.
    tip300_task = by_key["tip_rack_300"]
    slot_300 = f"slot {tip300_task['ot2_slot']}"
    print(f"\n  final: {slot_300} to {dispose_col} row1_2")
    panda, gripper = reconnect()
    gripper.move(GRIPPER_RELEASE_M, 0.1)
    enter_ot2(panda)
    try:
        pick_rack_and_get_pose(panda, gripper, pipeline, slot_300,
                               save_video=True, video_dir=VIDEO_DIR)
    except Exception as exc:
        print(f"  could not collect from {slot_300}: {exc}")
        exit_ot2(panda)
    else:
        exit_ot2(panda)
        panda, gripper = reconnect()
        transit_to_holding_area(panda)
        rec = start_recording(pipeline, f"final_{slot_300}_tip300", timestamp)
        try:
            dispose_to_row1_2_pos(panda, gripper, dispose_col)
        finally:
            stop_recording(*rec)
        return_from_transit2_to_home(panda)

    _final_dispose_one(by_key["reservoir"], f"{dispose_col}5", pipeline, timestamp)

    # The PCR plate is last so it stacks on the reservoir. By this point the
    # deck is nearly empty, so the short entry path is enough.
    pcr_task = by_key["pcr_plate"]
    slot_pcr = f"slot {pcr_task['ot2_slot']}"
    pcr_disp = f"{dispose_col}3"
    print(f"\n  final: {slot_pcr} to {pcr_disp.upper()}")
    panda, gripper = reconnect()
    gripper.move(GRIPPER_RELEASE_M, 0.1)
    navigate_into_ot2_empty_short(panda)
    panda, gripper = reconnect()
    gripper.move(GRIPPER_RELEASE_M, 0.1)
    try:
        pick_rack_and_get_pose(panda, gripper, pipeline, slot_pcr,
                               save_video=True, video_dir=VIDEO_DIR)
    except Exception as exc:
        print(f"  could not collect from {slot_pcr}: {exc}")
        exit_ot2(panda)
    else:
        exit_ot2(panda)
        panda, gripper = reconnect()
        transit_to_holding_area(panda)
        rec = start_recording(pipeline, f"final_{slot_pcr}_pcr", timestamp)
        try:
            dispose_to_holding_pos(panda, gripper, pcr_disp)
        finally:
            stop_recording(*rec)
        return_from_holding_to_home(panda, pcr_disp)

    print("\nDeck is empty.")
    return pipeline


def _final_dispose_one(task, dispose_pos, pipeline, timestamp):
    """Remove one item from the deck and return it to the trolley."""
    slot_label = f"slot {task['ot2_slot']}"
    rack_key = task["rack_key"]
    print(f"\n  final: {rack_key} from {slot_label} to {dispose_pos.upper()}")

    panda, gripper = reconnect()
    gripper.move(GRIPPER_RELEASE_M, 0.1)
    enter_ot2(panda)
    try:
        pick_rack_and_get_pose(panda, gripper, pipeline, slot_label,
                               save_video=True, video_dir=VIDEO_DIR)
    except Exception as exc:
        print(f"  could not collect from {slot_label}: {exc}")
        exit_ot2(panda)
        return

    exit_ot2(panda)
    panda, gripper = reconnect()
    transit_to_holding_area(panda)
    rec = start_recording(pipeline, f"final_{slot_label}_{rack_key}", timestamp)
    try:
        dispose_to_holding_pos(panda, gripper, dispose_pos)
    finally:
        stop_recording(*rec)
    return_from_holding_to_home(panda, dispose_pos)


# round dispatch

def run_swap(round_num, total_rounds, pipeline):
    """Run one round: populate an empty deck, or swap all five items."""
    dispose_col, pick_col, is_initial = get_columns_for_round(round_num)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tasks = build_swap_tasks(DECK_LAYOUT["racks"], pick_col=pick_col,
                             dispose_col=dispose_col)

    if is_initial and SKIP_INITIAL_POPULATION:
        print("SKIP_INITIAL_POPULATION is set, assuming round 1 was loaded by hand")
        return pipeline

    print(f"\n=== round {round_num}/{total_rounds}: "
          f"{'initial population' if is_initial else 'swap'} ===")
    if is_initial:
        print(f"  collecting from column {pick_col.upper()}")
    else:
        print(f"  returning to {dispose_col.upper()}, "
              f"collecting from {pick_col.upper()}")

    if is_initial:
        return run_initial_population(tasks, pick_col, pipeline, timestamp)

    by_key = {t["rack_key"]: t for t in tasks}
    try:
        panda, gripper = reconnect()
        pipeline = handle_5rack_swap(
            by_key["tip_rack_300"], by_key["tip_rack_20_1"],
            by_key["tip_rack_20_2"], by_key["reservoir"], by_key["pcr_plate"],
            panda, gripper, pipeline, timestamp, dispose_col, pick_col)
    except Exception as exc:
        print(f"swap round {round_num} failed: {exc}")

    return pipeline


def notify_controller(endpoint, payload):
    """Tell the OT-2 controller that the robot has finished."""
    url = f"http://{OT2_CONTROLLER_HOST}:{OT2_CONTROLLER_PORT}/{endpoint}"
    try:
        response = requests.post(url, json=payload, timeout=10)
        print(f"  notified controller /{endpoint}: {response.status_code}")
    except Exception as exc:
        print(f"  could not notify controller: {exc}")


# hTTP server

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

_pipeline_lock = threading.Lock()
_pipeline = None
_busy = False


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        print("starting the camera")
        _pipeline = initialize_camera()
    return _pipeline


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "busy": _busy})


@app.route("/prepare_racks", methods=["POST"])
def prepare_racks():
    """Load the labware for a round. Returns immediately and works in the
    background, calling back on /racks_ready when the deck is ready."""
    global _busy, _pipeline
    data = request.json or {}
    round_num = data.get("round", 1)
    total_rounds = data.get("total_rounds", TOTAL_ROUNDS)

    if _busy:
        return jsonify({"status": "rejected", "reason": "robot is busy"}), 503

    _busy = True
    print(f"\nrequest: prepare_racks round {round_num}/{total_rounds}")

    def task():
        global _busy, _pipeline
        status = "success"
        try:
            panda, gripper = reconnect()
            panda.move_to_joint_position(Q_HOME, speed_factor=0.03)
            with _pipeline_lock:
                _pipeline = get_pipeline()
                _pipeline = run_swap(round_num, total_rounds, _pipeline)
            panda, gripper = reconnect()
            panda.move_to_joint_position(Q_HOME, speed_factor=0.03)
        except Exception as exc:
            print(f"round {round_num} failed: {exc}")
            status = "failed"
        finally:
            _busy = False
            notify_controller("racks_ready",
                              {"round": round_num, "status": status})

    threading.Thread(target=task, daemon=True).start()
    return jsonify({"status": "accepted", "round": round_num})


@app.route("/cleanup_racks", methods=["POST"])
def cleanup_racks():
    """Clear the deck at the end of a full run."""
    global _busy, _pipeline
    data = request.json or {}
    total_rounds = data.get("total_rounds", TOTAL_ROUNDS)
    dispose_col = get_dispose_col_for_cleanup(total_rounds)

    if _busy:
        return jsonify({"status": "rejected", "reason": "robot is busy"}), 503

    _busy = True
    print(f"\nrequest: cleanup_racks into column {dispose_col.upper()}")

    def task():
        global _busy, _pipeline
        status = "success"
        try:
            panda, gripper = reconnect()
            panda.move_to_joint_position(Q_HOME, speed_factor=0.03)
            with _pipeline_lock:
                _pipeline = get_pipeline()
                _pipeline = run_final_disposal(dispose_col, _pipeline)
            panda, gripper = reconnect()
            panda.move_to_joint_position(Q_HOME, speed_factor=0.03)
        except Exception as exc:
            print(f"final disposal failed: {exc}")
            status = "failed"
        finally:
            _busy = False
            notify_controller("cleanup_complete", {"status": status})

    threading.Thread(target=task, daemon=True).start()
    return jsonify({"status": "accepted", "message": "final disposal started"})


if __name__ == "__main__":
    print("=" * 60)
    print("  Rack exchange server")
    print(f"  listening on {RACK_SERVER_HOST}:{RACK_SERVER_PORT}")
    print(f"  controller at {OT2_CONTROLLER_HOST}:{OT2_CONTROLLER_PORT}")
    print(f"  rounds per full run: {TOTAL_ROUNDS}")
    print("=" * 60)

    print("moving to home")
    panda, gripper = reconnect()
    gripper.move(GRIPPER_RELEASE_M, 0.1)
    panda.move_to_joint_position(Q_HOME, speed_factor=0.03)
    print("robot ready")

    app.run(host=RACK_SERVER_HOST, port=RACK_SERVER_PORT,
            debug=False, use_reloader=False)
