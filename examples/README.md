# Examples

Scripts to run each perception step on a single image, without a robot.
Sample frames are in `images/`, results are written to `output/`.

Start with:

```bash
python examples/check_setup.py
```

which checks the packages, that the Git LFS model files came down as real
files rather than pointers, and whether the vision servers are up.

| Image | Used for |
|---|---|
| `deck_feature.png` | recessed deck feature and its pose |
| `rack_above_slot.png` | spring and slot edge |
| `rack_on_background.png` | rack edge, white 96-well plate |
| `rack_on_background2.png` | rack edge, transparent tip rack |
| `rack_on_background.png` | rack edge, black tip rack |

## Spring and slot edge

Needs no server.

```bash
python examples/demo_spring_and_slot_edge.py examples/images/rack_above_slot.png
```

Pass `--rack-corner x,y` and `--rack-slope m` to also print the correction the
controller would command. `--stage fine` skips the crop, for frames taken at
the close-range height where only one slot is in view.

## Rack edge and corner

Two methods, as in the thesis.

```bash
export VISION_PC_HOST=<vision pc>
python examples/demo_rack_edge.py examples/images/rack_on_background.png
python examples/demo_rack_edge.py examples/images/rack_on_background.png --method gradient
```

The default segments the background with SAM 3, crops to drop the mask
boundary, then fits with Sobel and RANSAC. `--method gradient` is the earlier
approach: no model, no server and no crop, working straight off the raw frame.

The two agree on the black tip rack and the transparent tip rack, within a few
pixels. On the white 96-well plate the gradient method fails: the plate is
nearly the same brightness as the cardboard behind it, so its top edge barely
registers and the row-energy peak lands elsewhere in the frame. Segmentation
is what makes that case work.

`make_edge_pipeline_figure.py` draws the nine stages of the gradient method,
which is the quickest way to see where it went wrong on a given frame:

```bash
python examples/make_edge_pipeline_figure.py examples/images/rack_on_background.png
```

## Deck feature

```bash
export VISION_PC_HOST=<vision pc>
python examples/demo_deck_feature.py examples/images/deck_feature.png
```

Writes the segmentation with its four ordered corners, and the fitted
rectangle with its coordinate frame. Reprojection error under about 2 px is
fine, over 5 px means the mask is wrong.

Camera intrinsics default to a RealSense D435 at 1920x1080. Pass
`--fx --fy --cx --cy` for a different camera, or the distances will be wrong.

## Your own images

Any 1920x1080 wrist-camera frame. A different resolution or camera mounting
means revisiting the crop values in `robot/config.py`.
