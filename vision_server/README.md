# Vision PC

Two Flask servers that wrap SAM 3, and one that wraps SAM-6D for the
pose-estimated grasp. All need a GPU. Start these before the
robot server, since the robot connects out to them.

## Install

SAM 3 is not on PyPI, so install it from its own repository into this
environment first, then:

```bash
conda create -n vision python=3.10
conda activate vision
pip install -r requirements.txt
```

Check that `from sam3.model_builder import build_sam3_image_model` works
before going further.

## Run

Two terminals:

```bash
python background_segmentation_server.py    # port 5001
python deck_pose_server.py                  # port 4001
```

Confirm both are up:

```bash
curl http://localhost:5001/health
curl http://localhost:4001/health
```

Ports and bind addresses can be overridden with `SEGMENTATION_HOST`,
`SEGMENTATION_PORT`, `DECK_POSE_HOST` and `DECK_POSE_PORT`.

## What each one does

**background_segmentation_server.py** takes a camera frame, prompts SAM 3
with the word `background`, blacks out every pixel it returns, and sends the
result back. This is what lets the rack edge be extracted reliably: running
Sobel on the raw frame picks up the bench, the shadows and whatever else is
behind the rack, and the fitted edge wanders. Against a black background
there is only one strong horizontal transition.

**deck_pose_server.py** segments the recessed rounded rectangle on the OT-2
deck plate (104 mm x 28 mm), fits a minimum-area rectangle, orders the four
corners consistently, and solves PnP with `SOLVEPNP_IPPE` since the corners
are coplanar. It returns the 4x4 pose along with quality metrics, of which
the reprojection error is the useful one: under 2 px is good, over 5 px means
something is wrong with the segmentation.

Depth is cross-checked against the size the feature should appear given its
known dimensions. If the sensor and the geometry disagree by more than 5 mm
the geometric estimate is used, which covers dropouts on the shiny deck.

## SAM-6D pose server (pose-estimated grasp)

`sam6d_pose_server.py` estimates the 6D pose of a labware item on the trolley
for the pose-estimated grasp condition. The robot sends one aligned 640x480
RGB-D frame and the labware name; the server runs SAM-6D instance
segmentation (FastSAM proposals matched to CAD templates) and pose
estimation, and returns `T_obj_cam`.

SAM-6D is not included here (it has its own licence terms). Set it up from
https://github.com/JiehongLin/SAM-6D in its own environment, add inference
scripts for custom objects that take a single RGB-D frame and print the 4x4
pose (`Instance_Segmentation_Model_Chem/run_inference_custom_chemistry.py`
and `Pose_Estimation_Model_Chem/run_inference_custom_chemistry.py`, adapted
from SAM-6D's custom-data demo), then:

- put one CAD model per labware type, in millimetres, at
  `$SAM6D_DATA_DIR/<name>_rack.ply` (`<name>` is `black`, `blue`, `white` or
  `reservoir`, the names used in the experiments);
- render its templates with SAM-6D's renderer into
  `$SAM6D_DATA_DIR/<name>_rack/templates`;
- write the colour-camera intrinsics at 640x480 to `$SAM6D_CAMERA_JSON`.

```bash
export SAM6D_ROOT=/path/to/SAM-6D SAM6D_DATA_DIR=/path/to/labware SAM6D_PYTHON=/path/to/sam6d-env/bin/python
python sam6d_pose_server.py                 # port 6000
```

On the robot PC, `robot/control/pose_estimated_grasp.py` calls it.
