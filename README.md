# Robotic Labware Replacement for Multi-Day OT-2 Workflows

Code for the paper *Robotic Labware Replacement for Multi-Day OT-2 Workflows*
(under review).

A Franka Emika Panda on a repositionable trolley replaces labware on an
Opentrons OT-2 between experiments. The OT-2 is localised from a recessed
feature in its deck plate, and residual translational and yaw misalignment is
corrected before insertion by coarse-to-fine alignment of geometric
references: the lower edge and corner of the held labware, the retaining
spring of the target slot, and the slot edge. No markers are attached to the
instrument or the labware.

## Paper to code

| Paper | Code |
| --- | --- |
| Sec. II-A, system overview and orchestration | `robot/rack_exchange_server.py`, `ot2_controller/titration_controller.py`, `ot2_protocol/` |
| Sec. II-A, pose-estimated grasp (SAM-6D) | `vision_server/sam6d_pose_server.py`, `robot/control/pose_estimated_grasp.py` |
| Sec. II-B, OT-2 localisation from the deck feature | `vision_server/deck_pose_server.py`, `robot/control/slot_localisation.py` |
| Sec. II-C, labware edge and corner | `vision_server/background_segmentation_server.py`, `robot/perception/rack_edge.py` |
| Sec. II-C, retaining spring and slot edge | `robot/models/spring_yolov9c_seg.pt`, `training/train_spring_detector.py`, `robot/perception/slot_edge.py` |
| Sec. II-D, residual error and coarse-to-fine alignment | `robot/perception/alignment_error.py`, `robot/control/two_stage_alignment.py` |
| Sec. III-B, titration workflow and analysis | `ot2_controller/`, `ot2_protocol/`, `examples/demo_titration_fit.py` |

Alignment parameters are set in `robot/config.py`.

## Hardware

- Franka Emika Panda with Franka Hand, on a mobile workstation
- Intel RealSense D435i, wrist-mounted
- Opentrons OT-2
- GPU workstation for SAM 3 and SAM-6D inference (NVIDIA RTX 4090 used)

## Repository structure

```
vision_server/    SAM 3 background removal, deck-feature pose, SAM-6D labware pose
robot/            rack-exchange server, slot localisation, alignment, grasping
  perception/     labware edge, slot edge, alignment error
  control/        slot localisation, coarse-to-fine alignment, pose-estimated grasp
  models/         trained retaining-spring detector (YOLOv9c-seg)
ot2_controller/   experiment sequencing and titration image analysis
ot2_protocol/     OT-2 protocol, experiment server, labware definitions
training/         spring-detector training script
examples/         robot-free examples on recorded images and data
tests/            regression tests for the perception modules
```

## Installation

Model weights are stored with Git LFS.

```bash
git lfs install
git clone <repository-url>
cd geometry-based-rack-alignment-ot2
pip install -r robot/requirements.txt
```

SAM 3 and SAM-6D are installed from their own repositories; see
`vision_server/README.md`. Each machine (vision PC, robot PC, controller PC,
OT-2) has its own requirements and instructions in the corresponding folder.
Network addresses and credentials are read from `.env` (template:
`.env.example`).

## Examples

The examples run on recorded data and do not need the robot.

```bash
python examples/check_setup.py
python examples/demo_spring_and_slot_edge.py examples/images/rack_above_slot.png
python examples/demo_titration_fit.py
python tests/test_perception.py
```

`demo_rack_edge.py` and `demo_deck_feature.py` additionally require the
SAM 3 servers. See `examples/README.md`.

## Running the system

Start the vision servers, then the robot server, then the controller:

```bash
python vision_server/background_segmentation_server.py   # port 5001
python vision_server/deck_pose_server.py                 # port 4001
python vision_server/sam6d_pose_server.py                # port 6000, pose-estimated grasp only
python robot/rack_exchange_server.py                     # robot PC
python ot2_controller/titration_controller.py            # controller PC
```

The hand-eye transformations, taught joint waypoints, feature-to-slot offsets
and alignment target windows are specific to the cell and must be
recalibrated for a new setup (`robot/config.py`,
`robot/control/holding_area.py`, `robot/control/pose_estimated_grasp.py`).

## Citation

The citation will be added after publication.

## Acknowledgements

The titration workflow builds on the HTE robotic titration workstation
(MIT licence); the included and modified files are listed in
[NOTICE.md](NOTICE.md). The system uses SAM 3, SAM-6D and Ultralytics YOLO.

## License

MIT, see [LICENSE](LICENSE).
