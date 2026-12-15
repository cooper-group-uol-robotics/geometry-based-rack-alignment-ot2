# Examples

Each script runs one processing step on a recorded image or data file,
without the robot. Results are written to `output/`.

```bash
python examples/check_setup.py
```

checks the installed packages, the Git LFS model files and the availability
of the vision servers.

| Script | Input | Requires |
| --- | --- | --- |
| `demo_spring_and_slot_edge.py` | `images/rack_above_slot.png` | -- |
| `demo_rack_edge.py` | `images/rack_on_background*.png` | SAM 3 segmentation server |
| `demo_deck_feature.py` | `images/deck_feature.png` | SAM 3 deck-pose server |
| `demo_titration_fit.py` | `data/titration_round4_sample1.csv` | -- |

## Spring and slot edge (Sec. II-C)

```bash
python examples/demo_spring_and_slot_edge.py examples/images/rack_above_slot.png
```

`--rack-corner x,y` and `--rack-slope m` additionally output the resulting
correction. `--stage fine` processes the full frame, as at the fine height.

## Labware edge and corner (Sec. II-C)

```bash
export VISION_PC_HOST=<vision-pc>
python examples/demo_rack_edge.py examples/images/rack_on_background.png
```

The three sample images show a 96-well plate and two tip racks.

## Deck feature (Sec. II-B)

```bash
export VISION_PC_HOST=<vision-pc>
python examples/demo_deck_feature.py examples/images/deck_feature.png
```

Outputs the segmentation with the ordered corners and the estimated feature
frame. The default intrinsics are approximate values for a 1920x1080
RealSense colour stream; calibrated values are passed with
`--fx --fy --cx --cy`.

## Titration fit (Sec. III-B)

```bash
python examples/demo_titration_fit.py
```

Fits a fourth-order polynomial and a linear plateau to the hue curve of one
recorded sample and reports the transition volume and the HCl concentration
estimate.
