# Vision PC

Two Flask servers that wrap SAM 3. Both need a GPU. Start these before the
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
