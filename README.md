# Geometry-based rack alignment for the Opentrons OT-2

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

Chapter 5 of the thesis has the full method and the experiments.

## Machines

```
  vision PC                    robot PC                controller PC        OT-2
  ---------                    --------                -------------        ----
  background segmentation  <-- rack exchange server <-- titration        --> experiment
    :5001                        :5001                   controller :5000     server
  deck pose estimation     <--
    :4001                                                    |                  |
                                                             +--- SMB share ----+
```

- **vision PC**, runs SAM 3 behind two Flask servers. Needs a GPU.
- **robot PC**, drives the arm and wrist camera, runs the alignment.
- **controller PC**, sequences four experiments, publishes config over SMB,
  analyses the images.
- **OT-2**, runs the titration protocol.

Start the vision servers first, then the robot server, then the controller.

## Layout

```
vision_server/     background_segmentation_server.py, deck_pose_server.py

robot/             rack_exchange_server.py    entry point, HTTP API, swap sequence
                   config.py                  site-specific settings
  control/         slot_localisation.py       deck feature to slot pose, pickup
                   two_stage_alignment.py     coarse then fine, insertion
                   holding_area.py            taught trolley joint positions
  perception/      rack_edge.py               rack edge and corner, via SAM 3
                   rack_edge_gradient.py      same, from gradients, no server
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

baseline/          colour_marker.py           painted-marker rack reference,
                                              the baseline the corner replaced

training/          train_spring_detector.py   retrain the spring detector

examples/          run one perception step on one image, no robot needed
                   check_setup.py             preflight before anything else
                   demo_marker_vs_corner.py   both rack references, one frame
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

To see why the rack corner replaced the painted marker, run both on the same
frame:

```bash
python examples/demo_marker_vs_corner.py examples/images/rack_with_marker.png
```

The spring detector ships trained, in `robot/models/`. `training/` has the
script if you need to retrain it for a different camera or a different slot:

```bash
python training/train_spring_detector.py --data path/to/data.yaml
```

The titration analysis runs on a saved curve, with no OT-2 and no images:

```bash
python examples/demo_titration_fit.py
```

That is Round 4, Sample 1 of the analysed run, and it prints the 28.1 uL
transition and 70.2 mM estimate reported in the thesis.

Then see the README in `vision_server/`, `robot/`, `ot2_controller/` and
`ot2_protocol/` for each machine. Copy `.env.example` to `.env` first. Every
address, hostname and credential in the repository is a placeholder.

## Calibration

Nothing here transfers to another cell unchanged:

- `T_CAM_EE` in `robot/config.py`, redo if the camera is remounted.
- Joint waypoints in `robot/control/holding_area.py` and the top of
  `rack_exchange_server.py`, taught by hand for one trolley and OT-2 position.
- Alignment target windows in `robot/config.py`, measured from images of
  correctly seated racks.
- Crop regions, which assume the rack appears in a particular part of the frame.

The deck feature dimensions and slot offsets should carry over to any OT-2
given the standard deck, but this was only checked on one instrument.

## Attribution

The titration chemistry and analysis build on the HTE robotic titration
workstation of Yuan Li, included here under her MIT licence with three
modifications for unattended multi-round operation. See [NOTICE.md](NOTICE.md).
The repository is self-contained, with no other repository to fetch.

## Licence

MIT, see [LICENSE](LICENSE).
