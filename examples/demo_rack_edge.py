"""
Find the rack lower edge and reference corner in a single image.

This is the measurement the robot makes once per rack, while holding it
outside the OT-2 against the plain background board.

    python examples/demo_rack_edge.py examples/images/rack_on_background.png

Two methods are available. The default removes the background with the
segmentation server first, then fits the edge with Sobel and RANSAC. Passing
--method gradient uses the direct gradient method instead, which needs no
server at all.
"""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "robot"))

from config import (RACK_CROP_BOTTOM, RACK_CROP_LEFT,  # noqa: E402
                    RACK_CROP_RIGHT, RACK_CROP_TOP, SEGMENTATION_URL)
from perception.rack_edge import detect_rack_bottom_edge_from_image  # noqa: E402
from perception.rack_edge_gradient import (  # noqa: E402
    detect_rack_bottom_edge_gradient)

# Results go here, next to the scripts, so they are easy to find.
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)



def remove_background(image_bgr):
    """
    Ask the segmentation server to black out everything but the rack.

    Same request the robot makes. Written out here rather than imported from
    control.two_stage_alignment so the demo does not pull in the Franka driver.
    """
    import base64
    import io

    import requests
    from PIL import Image

    buffered = io.BytesIO()
    Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)).save(
        buffered, format="PNG")

    try:
        response = requests.post(
            f"{SEGMENTATION_URL}/process_image",
            json={"image": base64.b64encode(buffered.getvalue()).decode()},
            timeout=60)
    except Exception as exc:
        print(f"  request failed: {exc}")
        return None

    if response.status_code != 200:
        print(f"  server returned {response.status_code}")
        return None

    result = response.json()
    if not result.get("success"):
        print(f"  segmentation failed: {result.get('error')}")
        return None

    decoded = np.array(Image.open(io.BytesIO(base64.b64decode(result["image"]))))
    return cv2.cvtColor(decoded, cv2.COLOR_RGB2BGR)


def _report(corner, params, out_path, annotated):
    """Print the reference and save the annotated frame."""
    if params is None:
        print("\nno edge found. Not enough gradient evidence in the crop.")
        return

    m, c = params
    print("\nresult")
    print(f"  reference corner : {corner}")
    print(f"  fitted line      : y = {m:.6f}x + {c:.2f}")
    print(f"  edge angle       : {np.degrees(np.arctan(m)):+.3f} deg from horizontal")
    print("\nThe corner is the rack-side reference point for translation, and")
    print("the slope is the rack-side reference for the yaw correction.")

    if annotated is not None:
        cv2.imwrite(out_path, annotated)
        print(f"\nwrote {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--method", choices=["segmented", "gradient"],
                    default="segmented",
                    help="segmented uses SAM 3 then Sobel and RANSAC; "
                         "gradient works straight off the raw frame")
    ap.add_argument("--out", default=os.path.join(OUTPUT_DIR, "rack_edge_result.png"))
    args = ap.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"could not read {args.image}")
    print(f"input {args.image}  {image.shape[1]}x{image.shape[0]}")

    if args.method == "gradient":
        # No crop here. The crop belongs to the segmented method, where it
        # removes the mask boundary SAM 3 leaves at the image margins. This
        # method has nothing to trim, and excludes the margins itself by only
        # searching rows 0.10H to 0.90H for the edge.
        print("direct gradient method, no segmentation, no server, no crop")
        pL, pR, params, pts, corner, annotated = detect_rack_bottom_edge_gradient(image)
        _report(pL, params, args.out, annotated)
        return

    print(f"asking {SEGMENTATION_URL} to remove the background")
    source = remove_background(image)
    if source is None:
        raise SystemExit(
            "segmentation server did not respond. Start it on the vision PC, "
            "or use --method gradient, which needs no server.")
    blacked = int((source.reshape(-1, 3).sum(axis=1) == 0).sum())
    print(f"  {blacked:,} px blacked out "
          f"({100 * blacked / (image.shape[0] * image.shape[1]):.1f}% of frame)")

    pL, pR, params, pts, corner, annotated = detect_rack_bottom_edge_from_image(
        source,
        crop_top=RACK_CROP_TOP, crop_bottom=RACK_CROP_BOTTOM,
        crop_left=RACK_CROP_LEFT, crop_right=RACK_CROP_RIGHT,
        target_slot="demo", notify=False)

    _report(pL, params, args.out, annotated)


if __name__ == "__main__":
    main()
