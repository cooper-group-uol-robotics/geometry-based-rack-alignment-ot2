# Geometry-based rack alignment for the Opentrons OT-2

> **Branch `rap`: code for the paper "Robotic Labware Replacement for Multi-Day
> OT-2 Workflows".** This branch contains only what the paper uses. The
> `master` branch holds the extended version, including a colour-marker
> baseline and an earlier gradient-only edge method that are not part of the
> paper.

Code for a robot cell that swaps labware in and out of an Opentrons OT-2
without anyone in the room. A Franka Emika Panda takes used racks off the
deck, puts them back on a trolley, loads fresh ones, and tells the OT-2 when
to start the next experiment.

The alignment is computed from geometry measured in the image rather than
predicted by a learned model: the lower edge and corner of the held rack, the
retaining spring in the target slot, and the slot's top edge. The corner to
spring offset gives the translation, the angle between the two edges gives the
rotation. Nothing is attached to the labware and nothing is retrained per rack
type.

Slots are located from the recessed rounded rectangle machined into the deck
plate, rather than a stick-on marker, so the offsets to each slot stay valid.

Two grasping conditions are supported, as in the paper: a nominal grasp at a
taught pickup pose, and a pose-estimated grasp computed from a SAM-6D pose
estimate of the labware on the trolley.

### Paper to code

| Paper | Code |
| --- | --- |
| Sec. II-B, OT-2 localisation from the deck feature | `vision_server/deck_pose_server.py`, `robot/control/slot_localisation.py` |
| Sec. II-A, pose-estimated grasp (SAM-6D) | `vision_server/sam6d_pose_server.py`, `robot/control/pose_estimated_grasp.py` |
| Sec. II-C, labware edge and corner | `vision_server/background_segmentation_server.py`, `robot/perception/rack_edge.py` |
| Sec. II-C, retaining spring and slot edge | `robot/models/spring_yolov9c_seg.pt`, `training/`, `robot/perception/slot_edge.py` |
| Sec. II-D, residual error and coarse-to-fine alignment | `robot/perception/alignment_error.py`, `robot/control/two_stage_alignment.py` |
| Sec. III-B, titration deployment | `robot/rack_exchange_server.py`, `ot2_controller/`, `ot2_protocol/` |

## Machines

Four machines, one job each.

| | Does | Listens on |
| --- | --- | --- |
| vision PC | SAM 3 behind two Flask servers, plus the SAM-6D pose server. Needs a GPU. | 5001 segmentation, 4001 deck pose, 6000 SAM-6D pose |
| robot PC | Drives the arm and wrist camera, runs the alignment. | 5001 rack exchange |
| controller PC | Sequences the experiments, publishes config, analyses the images. | 5000 |
| OT-2 | Runs the titration protocol. | -- |

Calls run one way down that list. The controller asks the robot PC for the
next set of racks; the robot PC asks the vision PC to segment a frame or to
locate the deck; the robot PC calls the controller back once the racks are in.
The controller and the OT-2 pass protocol files, camera triggers and images
through an SMB share rather than over HTTP.

Start the vision servers first, then the robot server, then the controller.

## Layout

```
vision_server/     background_segmentation_server.py, deck_pose_server.py,
                   sam6d_pose_server.py       labware 6D pose for grasping

robot/             rack_exchange_server.py    entry point, HTTP API, swap sequence
                   config.py                  site-specific settings
  control/         slot_localisation.py       deck feature to slot pose, pickup
                   two_stage_alignment.py     coarse then fine, insertion
                   holding_area.py            taught trolley joint positions
                   pose_estimated_grasp.py    SAM-6D pose to top-down grasp
  perception/      rack_edge.py               rack edge and corner, via SAM 3
                   slot_edge.py               target-slot edge
                   alignment_error.py         spring, translation and yaw error
  utils/           ik_solver.py, alignment_log.py, notifications.py
  models/          spring_yolov9c_seg.pt      trained spring detector (Git LFS)

ot2_controller/    titration_controller.py    round sequencing and analysis
                   setting/ utils/ analysis/ fit_functions/ models/ utils2/
                                              titration stack (Yuan Li, MIT)
                   weights/                   U-Net for well segmentation (LFS)

ot2_protocol/      experiment_server.py, titration_protocol.py, smb_client.py
                   labware/, config_files/

training/          train_spring_detector.py   retrain the spring detector

examples/          run one perception step on one image, no robot needed
                   check_setup.py             preflight before anything else
                   demo_titration_fit.py      indicator transition from a curve
  data/            titration_round4_sample1.csv
tests/             test_perception.py         regression against a baseline
```

## Setup

Clone with Git LFS installed, or the model files arrive as stubs:

```bash
git lfs install
git clone <repository-url>
cd geometry-based-rack-alignment-ot2
```

Then check it works, no robot and no server needed:

```bash
python examples/check_setup.py
python examples/demo_spring_and_slot_edge.py examples/images/rack_above_slot.png
```

`tests/test_perception.py` runs every detector against recorded values in
`tests/baseline.json`, which is the quickest way to tell whether a change
altered a result. Add or rename a sample image and re-record with `--update`.

The spring detector ships trained, in `robot/models/`. `training/` has the
script if you need to retrain it for a different camera or a different slot:

```bash
python training/train_spring_detector.py --data path/to/data.yaml
```

The titration analysis runs on a saved curve, with no OT-2 and no images:

```bash
python examples/demo_titration_fit.py
```

That is one recorded sample, and it prints its fitted indicator-transition
volume and the resulting concentration estimate.

Then see the README in `vision_server/`, `robot/`, `ot2_controller/` and
`ot2_protocol/` for each machine. Copy `.env.example` to `.env` first. Every
address, hostname and credential in the repository is a placeholder.

## Calibration

Nothing here transfers to another cell unchanged:

- `T_CAM_EE` in `robot/config.py` and `T_CAM_EE_GRASP` in
  `robot/control/pose_estimated_grasp.py`, redo if the camera is remounted.
- Joint waypoints in `robot/control/holding_area.py` and the top of
  `rack_exchange_server.py`, taught by hand for one trolley and OT-2 position.
- Alignment target windows in `robot/config.py`, measured from images of
  correctly seated racks.
- Crop regions, which assume the rack appears in a particular part of the frame.
- For the pose-estimated grasp: CAD models and SAM-6D templates for each
  labware type, and the observation pose and grasp heights in
  `robot/control/pose_estimated_grasp.py`.

The deck feature dimensions and slot offsets should carry over to any OT-2
given the standard deck, but this was only checked on one instrument.

## Attribution

The titration chemistry and analysis build on the HTE robotic titration
workstation of Yuan Li, included here under her MIT licence with three
modifications for unattended multi-round operation. See [NOTICE.md](NOTICE.md).
Apart from SAM 3 and SAM-6D, which are installed from their own repositories
(see `vision_server/README.md`), the repository is self-contained.

## Licence

MIT, see [LICENSE](LICENSE).
