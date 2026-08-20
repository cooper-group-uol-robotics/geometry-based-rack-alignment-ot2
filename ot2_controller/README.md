# Controller PC

Sequences a full run of four OT-2 experiments, coordinating the robot and the
OT-2, and analyses the resulting images.

## Install

Everything this needs is in the repository. Nothing has to be fetched from
elsewhere.

```bash
conda create -n ot2 python=3.10
conda activate ot2
pip install -r requirements.txt
```

The trained U-Net used for well segmentation is in `weights/` and comes down
with the clone via Git LFS. Make sure `git lfs install` was run before
cloning, otherwise that file arrives as a small text stub and segmentation
will fail with an unpickling error.

The `setting/`, `utils/`, `analysis/`, `fit_functions/`, `models/` and
`utils2/` packages are from Yuan Li's titration workstation and are included
under her MIT licence, three of them with modifications. See
[../NOTICE.md](../NOTICE.md) for exactly what changed and why.

## Run

```bash
python titration_controller.py
```

Set your addresses first, either in the environment or in the repository
`.env`: `ROBOT_HOST`, `ROBOT_PORT`, `CONTROLLER_HOST`, `CONTROLLER_PORT`,
`OUTPUT_DIR`, `SMB_PATH`.

## What one round looks like

1. POST `/prepare_racks` to the robot and wait for it to call back on
   `/racks_ready`. Roughly 30 minutes.
2. Build the liquid-handling config and mirror it to the SMB share.
3. Release the OT-2 protocol and wait for it to report completion. Roughly
   6.5 hours.
4. Analyse the captured images: segment the wells, convert to CIELAB, track
   the hue angle, fit the colour transition and extract the transition volume.
5. Next round, or POST `/cleanup_racks` after the fourth.

A full run is about 27.5 hours and needs roughly 30 minutes of manual
servicing afterwards to prepare the next samples and top up the bulk reagents
in slots 7 to 11.

## Deck layout

Slots 1, 2, 4, 5 and 6 hold the five items the robot exchanges every
experiment. Slot 3 is left clear for imaging. Slots 7 to 11 hold bulk
reagents and shared consumables that last a whole run and are replenished by
hand between runs.

Two water reservoirs are configured, slot 10 for rounds 1 and 2 and slot 8
for rounds 3 and 4, so one run does not exhaust the rinse water.
