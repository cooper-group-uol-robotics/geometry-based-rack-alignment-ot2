# Third-party components

## HTE robotic titration workstation

The titration chemistry, liquid-handling structure and colour analysis are
adapted from the HTE robotic titration workstation:

> https://github.com/yuanlee0325/HTE-robotic-titration-using-computer-vision
> MIT License, Copyright (c) 2025 Yuan Li

The original licence is included as `LICENSE-HTE-upstream`, and each file
taken from that project carries a header naming the source. The files are
included so that the trained U-Net weights for well segmentation are
available with the repository.

Files under `ot2_controller/`:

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

Modifications for four consecutive unattended experiments:

- `setting/setting_h2o2.py`: a second water reservoir (`reservoir_5`, slot 10);
  rounds 1-2 use slot 10 and rounds 3-4 slot 8.
- `analysis/analysis_h2o2.py`: missing reservoir entries are filled from the
  majority row instead of raising `ValueError`.
- `utils/master_h2o2.py`: if pre-estimation fails, a stored reservoir list is
  used.

Absolute paths were replaced with paths relative to this repository or with
placeholders.

## Other dependencies (not included)

- SAM 3: background removal and deck-feature segmentation (`vision_server/`).
- SAM-6D: labware pose estimation for the pose-estimated grasp (`vision_server/`).
- Ultralytics YOLOv9c-seg: architecture of the retaining-spring detector; the
  weights in `robot/models/` were trained for this work.
- `pysmb` and `tqdm` on the OT-2 (see `ot2_protocol/README.md`).
