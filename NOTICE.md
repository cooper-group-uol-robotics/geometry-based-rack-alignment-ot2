# Attribution

## Titration workstation (Yuan Li)

The titration chemistry, the liquid-handling structure and the colour
analysis are built on the HTE robotic titration workstation of Yuan Li:

> https://github.com/yuanlee0325/HTE-robotic-titration-using-computer-vision
> MIT License, Copyright (c) 2025 Yuan Li

That work is MIT licensed, which permits redistribution of both original and
modified versions provided the copyright and permission notice are kept. Her
licence is included here in full as `LICENSE-HTE-upstream`, and every file
taken from it carries a header naming the source.

This repository **includes** those files rather than asking you to fetch them,
so that one clone runs. That decision was made for a practical reason as well
as convenience: her repository does not ship the trained U-Net weights the
well segmentation needs, so a clone of it alone cannot run this workflow.

### Files taken from that project

Under `ot2_controller/`:

```
setting/setting_h2o2.py          modified
setting/settings_base.py
utils/master_h2o2.py             modified
utils/realsense.py
analysis/analysis_h2o2.py        modified
analysis/analysis_base.py
fit_functions/fitting_results.py
fit_functions/fittingmodels.py
models/inference_unet.py
models/unet_models.py
utils2/datastruct.py
weights/unet_params_104_lr_1e-05_h2o2.pt
```

### Modifications made for this work

Three files were changed, all to support four consecutive unattended rounds:

- **`setting/setting_h2o2.py`** adds `reservoir_5` in slot 10, a second water
  reservoir, so a four-round run does not exhaust the rinse water. Rounds 1
  and 2 use slot 10, rounds 3 and 4 use slot 8.
- **`analysis/analysis_h2o2.py`** fills missing reservoir entries from the
  majority row instead of raising `ValueError`. Upstream aborts the run when
  one well fails the hue condition.
- **`utils/master_h2o2.py`** wraps pre-estimation so a failure falls back to a
  stored reservoir list rather than ending the run.

The last two matter because a full run is roughly 27.5 hours and is meant to
proceed without an operator present.

Absolute paths from the original authors' machines were replaced with paths
resolved relative to this repository, or with neutral placeholders where they
were defaults of functions this workflow does not call.

## Libraries vendored on the OT-2 itself

The OT-2 cannot install packages, so `pysmb` and `tqdm` were copied onto it
by hand. They are **not** included here. Install them normally, or copy them
onto the robot as described in `ot2_protocol/README.md`.

## Models

- **SAM 3** is used for background removal and deck-feature segmentation. It
  is called through the servers in `vision_server/` and is not included.
- **YOLOv9c-seg** from Ultralytics is the architecture of the retaining-spring
  detector. The weights in `robot/models/` were trained for this work from 50
  annotated images of OT-2 retaining springs.
- **SAM-6D** is optionally used to estimate rack pose on the trolley, and is
  not included.
