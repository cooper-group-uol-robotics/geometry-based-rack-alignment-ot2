"""
Find the recessed deck feature in a single image and estimate its pose.

This is how the robot locates the OT-2 relative to its own base. The feature
is the rounded rectangle machined into the deck plate, 104 mm by 28 mm. It is
part of the instrument, so unlike a stick-on marker its offsets to each slot
do not change when something is moved.

    python examples/demo_deck_feature.py examples/images/deck_feature.png

Needs the deck pose server running on the vision PC. Two images are written:
the segmentation with the four ordered corners, and the fitted rectangle with
its coordinate frame.

Camera intrinsics default to a RealSense D435 at 1920x1080. Pass your own with
--fx --fy --cx --cy, otherwise the distances will be wrong even though the
segmentation is fine.
"""

import argparse
import base64
import os
import sys

import cv2
import numpy as np
import requests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "robot"))

from config import (DECK_FEATURE_LONG_M, DECK_FEATURE_PROMPT,  # noqa: E402
                    DECK_FEATURE_SHORT_M, DECK_POSE_URL)

# Results go here, next to the scripts, so they are easy to find.
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--fx", type=float, default=1380.0)
    ap.add_argument("--fy", type=float, default=1380.0)
    ap.add_argument("--cx", type=float, default=960.0)
    ap.add_argument("--cy", type=float, default=540.0)
    ap.add_argument("--prefix", default=os.path.join(OUTPUT_DIR, "deck_feature"))
    args = ap.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"could not read {args.image}")
    print(f"input {args.image}  {image.shape[1]}x{image.shape[0]}")

    # The server wants RGB and depth. There is no depth in a plain image, so
    # send a zero frame: the server falls back to estimating distance from the
    # feature's known size, which is what it does anyway when depth is poor.
    _, rgb_enc = cv2.imencode(".png", image)
    depth = np.zeros(image.shape[:2], np.uint16)
    _, depth_enc = cv2.imencode(".png", depth)

    payload = {
        "rgb": base64.b64encode(rgb_enc.tobytes()).decode(),
        "depth": base64.b64encode(depth_enc.tobytes()).decode(),
        "camera_params": {"fx": args.fx, "fy": args.fy,
                          "cx": args.cx, "cy": args.cy, "depth_scale": 0.001},
        "prompt": DECK_FEATURE_PROMPT,
        "real_width_m": DECK_FEATURE_LONG_M,
        "real_height_m": DECK_FEATURE_SHORT_M,
        "return_images": True,
    }

    print(f"asking {DECK_POSE_URL} for the pose")
    try:
        r = requests.post(f"{DECK_POSE_URL}/pose", json=payload, timeout=60)
    except Exception as exc:
        raise SystemExit(f"deck pose server not reachable: {exc}")

    if r.status_code != 200:
        raise SystemExit(f"server error: {r.text[:300]}")

    result = r.json()
    if not result.get("success"):
        raise SystemExit(f"pose estimation failed: {result.get('error')}")

    info = result["info"]
    T = np.array(result["T"])

    print("\nresult")
    print(f"  distance         : {info['distance_m']:.4f} m")
    print(f"  position x y z   : {T[0,3]:+.4f}  {T[1,3]:+.4f}  {T[2,3]:+.4f} m")
    print(f"  yaw              : {info['yaw_deg']:+.2f} deg")
    print(f"  long edge        : {info['long_edge_px']:.1f} px")
    print(f"  short edge       : {info['short_edge_px']:.1f} px")
    print(f"  aspect ratio     : {info['detected_aspect_ratio']:.2f}  "
          f"(true {info['expected_aspect_ratio']:.2f})")
    print(f"  reprojection     : {info['reprojection_error_px']:.2f} px")

    err = info["reprojection_error_px"]
    verdict = "good" if err < 2 else "acceptable" if err < 5 else "poor, check the mask"
    print(f"                     {verdict}")
    print(f"  depth source     : {info['depth_source']}")

    print("\n4x4 pose, camera frame to feature frame:")
    for row in T:
        print("   [" + "  ".join(f"{v:+8.4f}" for v in row) + "]")
    print("\nCombine this with the hand-eye transform and the stored")
    print("feature-to-slot offsets to get a slot pose in the robot base frame:")
    print("  T_base_slot = T_base_ee @ T_cam_ee @ T_cam_feature @ T_feature_slot")

    if "images" in result:
        for name, b64 in result["images"].items():
            data = np.frombuffer(base64.b64decode(b64), np.uint8)
            out = f"{args.prefix}_{name}.png"
            cv2.imwrite(out, cv2.imdecode(data, cv2.IMREAD_COLOR))
            print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
