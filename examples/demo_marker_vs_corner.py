"""
Compare the two rack-side references on the same frame.

The chapter's baseline comparison in one picture: the painted red marker and
the geometric rack corner, measured from the same image, both drawn against
the retaining spring they are aligned to.

    python examples/demo_marker_vs_corner.py examples/images/rack_with_marker.png

Use a frame taken above the target slot, with the marker still on the rack.
The marker is found by hue, the corner by fitting the rack's lower edge, so
neither depends on the other and the two can be read side by side.

What the chapter reports is that both work when the marker is clearly visible,
and that the marker is the one that stops working first: under shadow from a
neighbouring rack, or glare off the plastic, or once the paint has worn. The
corner needs no paint and survives both.
"""

import argparse
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "robot"))
sys.path.insert(0, ROOT)

from baseline.colour_marker import find_marker_centre  # noqa: E402
from config import (RACK_CROP_BOTTOM, RACK_CROP_LEFT,  # noqa: E402
                    RACK_CROP_RIGHT, RACK_CROP_TOP)
from perception.rack_edge import detect_rack_bottom_edge_from_image  # noqa: E402

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MARKER_COLOUR = (0, 0, 255)
CORNER_COLOUR = (0, 200, 255)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", help="frame of the held rack, marker still on it")
    p.add_argument("--out", default=os.path.join(OUTPUT_DIR,
                                                 "marker_vs_corner.png"))
    a = p.parse_args()

    image = cv2.imread(a.image)
    if image is None:
        raise SystemExit(f"could not read {a.image}")

    marker = find_marker_centre(image)
    if marker is None:
        print("marker: not found "
              "(shadowed, worn, or the hue bands need widening)")
    else:
        print(f"marker: x={marker[0]} y={marker[1]}")

    left_corner, _right, line, _fit, _corner, _annotated = (
        detect_rack_bottom_edge_from_image(
            image,
            crop_top=RACK_CROP_TOP, crop_bottom=RACK_CROP_BOTTOM,
            crop_left=RACK_CROP_LEFT, crop_right=RACK_CROP_RIGHT,
            notify=False,
        )
    )
    corner = left_corner
    if corner is None:
        print("corner: not found (too few edge pixels to fit a line)")
    else:
        slope = line[0]
        print(f"corner: x={corner[0]:.0f} y={corner[1]:.0f}  slope={slope:+.4f}")

    out = image.copy()
    if marker is not None:
        cv2.circle(out, marker, 7, MARKER_COLOUR, -1)
        cv2.putText(out, "marker", (marker[0] + 12, marker[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, MARKER_COLOUR, 2)
    if corner is not None:
        pt = (int(corner[0]), int(corner[1]))
        cv2.circle(out, pt, 7, CORNER_COLOUR, -1)
        cv2.putText(out, "corner", (pt[0] + 12, pt[1] + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, CORNER_COLOUR, 2)

    if marker is not None and corner is not None:
        dx = int(corner[0]) - marker[0]
        dy = int(corner[1]) - marker[1]
        print(f"offset between the two references: dx={dx} dy={dy} px")
        print("Both are valid rack-side references; they sit at different "
              "points on the rack, so the target windows differ.")

    cv2.imwrite(a.out, out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
