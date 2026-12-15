# Robot PC

Controls the Franka Emika Panda and the wrist-mounted RealSense camera, and
runs slot localisation, alignment and insertion.

## Installation

```bash
conda create -n robot python=3.10
conda activate robot
pip install -r requirements.txt
```

Inverse kinematics runs in a separate environment, as roboticstoolbox and the
Franka driver have conflicting dependencies:

```bash
conda create -n ik python=3.10
conda activate ik
pip install -r requirements-ik.txt
```

Set `IK_PYTHON_BIN` in `.env` to the interpreter of this environment.

## Configuration

| File | Contents |
| --- | --- |
| `config.py` | hand-eye transformation, feature-to-slot offsets, crop regions, spring-detection threshold, alignment target windows and tolerances |
| `control/holding_area.py` | taught joint positions on the trolley |
| `rack_exchange_server.py` | taught transit joint positions |
| `control/pose_estimated_grasp.py` | hand-eye transformation, observation pose and grasp heights for the pose-estimated grasp |

The committed values correspond to the experimental cell and must be
recalibrated for a different setup. The alignment target windows are the
corner-spring offsets of correctly seated labware, measured at the coarse and
fine heights.

## Running

```bash
python rack_exchange_server.py
```

The server exposes:

```
POST /prepare_racks   {"round": 1, "total_rounds": 4}
POST /cleanup_racks   {"total_rounds": 4}
GET  /health
```

Both POST requests run asynchronously and call back to the controller at
`/racks_ready` or `/cleanup_complete` on completion.

## Modules

| Module | Function |
| --- | --- |
| `control/slot_localisation.py` | slot pose from the deck-feature pose, nominal grasp |
| `control/pose_estimated_grasp.py` | grasp from the SAM-6D labware pose |
| `control/two_stage_alignment.py` | coarse-to-fine alignment and insertion |
| `perception/rack_edge.py` | labware lower edge and corner |
| `perception/slot_edge.py` | target-slot edge |
| `perception/alignment_error.py` | spring detection, corner-spring displacement and edge angle |
| `tools/test_spring_detector.py` | spring detection on a single image |
