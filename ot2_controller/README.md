# Controller PC

Sequences a run of four OT-2 experiments, coordinates the robot and the OT-2,
and analyses the captured images.

## Installation

```bash
conda create -n ot2 python=3.10
conda activate ot2
pip install -r requirements.txt
```

The U-Net weights for well segmentation (`weights/`) are stored with Git LFS.
The `setting/`, `utils/`, `analysis/`, `fit_functions/`, `models/` and
`utils2/` packages are adapted from the HTE robotic titration workstation
(MIT licence); see [../NOTICE.md](../NOTICE.md).

## Running

```bash
python titration_controller.py
```

Required variables (environment or `.env`): `ROBOT_HOST`, `ROBOT_PORT`,
`CONTROLLER_HOST`, `CONTROLLER_PORT`, `OUTPUT_DIR`, `SMB_PATH`.

## Sequence of one round

1. `POST /prepare_racks` to the robot; wait for `/racks_ready`.
2. Write the liquid-handling configuration to the SMB share.
3. Start the OT-2 protocol; wait for completion.
4. Analyse the images: well segmentation, CIELAB conversion, hue angle, fit
   of the colour transition and transition volume.
5. Next round, or `POST /cleanup_racks` after round 4.

## Deck layout

| Slot | Content | Exchanged |
| --- | --- | --- |
| 1 | 20 uL tip rack (titration) | every experiment |
| 2 | 12-well HCl sample reservoir | every experiment |
| 3 | free (plate imaging) | -- |
| 4 | 300 uL tip rack (sample transfer) | every experiment |
| 5 | 96-well reaction plate | every experiment |
| 6 | 20 uL tip rack (pre-estimation) | every experiment |
| 7 | NaOH reservoir | per run |
| 8, 10 | rinse water (slot 10: rounds 1-2; slot 8: rounds 3-4) | per run |
| 9 | methyl orange | per run |
| 11 | 300 uL tip rack (indicator transfer and mixing) | per run |
