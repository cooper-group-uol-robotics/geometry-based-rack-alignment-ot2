"""
Find the retaining spring and the target-slot edge in a single image.

These are the two slot-side measurements the robot takes on every frame while
correcting. The spring centre gives the reference point for translation, and
the slot edge gives the reference for yaw.

    python examples/demo_spring_and_slot_edge.py examples/images/rack_above_slot.png

This one needs no server. Everything runs locally with the trained spring
detector in robot/models, so it is the quickest way to check the repo works.

To see the full correction the controller would command, pass a rack corner
and edge slope as they would have been measured outside the OT-2:

    --rack-corner 700,700 --rack-slope -0.02

Without them only the spring and slot edge are reported.
"""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "robot"))

from config import (COARSE_SPRING_CROP, FINE_SPRING_CROP,  # noqa: E402
                    SPRING_CONF_THRESHOLD, SPRING_MODEL_PATH)

# Results go here, next to the scripts, so they are easy to find.
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--stage", choices=["coarse", "fine"], default="coarse",
                    help="coarse crops the frame to the expected target slot "
                         "first; fine passes the whole frame")
    ap.add_argument("--rack-corner", default=None, help="x,y of the rack corner")
    ap.add_argument("--rack-slope", type=float, default=None)
    ap.add_argument("--out", default=os.path.join(OUTPUT_DIR, "spring_slot_result.png"))
    args = ap.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"could not read {args.image}")
    print(f"input {args.image}  {image.shape[1]}x{image.shape[0]}")
    print(f"stage {args.stage}")

    from ultralytics import YOLO
    print(f"loading spring detector from {SPRING_MODEL_PATH}")
    model = YOLO(SPRING_MODEL_PATH)

    crop = COARSE_SPRING_CROP if args.stage == "coarse" else FINE_SPRING_CROP
    H, W = image.shape[:2]
    region = image[crop["top"]:H - crop["bottom"], crop["left"]:W - crop["right"]]

    result = model.predict(region, verbose=False)[0]
    if result.boxes is None or len(result.boxes) == 0:
        print("\nno spring detected. The held rack may be covering it; the")
        print("controller responds by moving down and looking again.")
        return

    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    best = int(np.argmax(confs))

    print(f"\nspring detections: {len(boxes)}")
    for i, (b, cf) in enumerate(zip(boxes, confs)):
        x1, y1, x2, y2 = b.astype(int) + np.array(
            [crop["left"], crop["top"], crop["left"], crop["top"]])
        mark = "  <- highest confidence" if i == best else ""
        print(f"  centre ({(x1+x2)//2:>5}, {(y1+y2)//2:>5})  "
              f"conf {cf:.3f}  "
              f"{'accepted' if cf >= SPRING_CONF_THRESHOLD else 'below threshold'}{mark}")

    x1, y1, x2, y2 = boxes[best].astype(int) + np.array(
        [crop["left"], crop["top"], crop["left"], crop["top"]])
    spring_centre = ((x1 + x2) // 2, (y1 + y2) // 2)

    # Slot edge, anchored on the spring detection.
    from perception.slot_edge import get_edge_line_debug
    info, _ = get_edge_line_debug(image, result,
                                  crop["left"], crop["top"],
                                  crop["right"], crop["bottom"])

    vis = image.copy()
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.circle(vis, spring_centre, 10, (255, 0, 0), -1)
    cv2.putText(vis, f"spring {spring_centre}", (x1, max(y1 - 12, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

    if info["success"]:
        p1, p2 = info["p1_global"], info["p2_global"]
        slope = info["slope"]
        print(f"\nslot edge")
        print(f"  fitted from  {p1} to {p2}")
        print(f"  slope        {slope:+.6f}  "
              f"({np.degrees(np.arctan(slope)):+.3f} deg from horizontal)")
        rl, rt, rr, rb = info["roi_box"]
        cv2.rectangle(vis, (rl, rt), (rr, rb), (255, 0, 0), 2)
        cv2.putText(vis, "slot edge ROI", (rl, max(rt - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        cv2.line(vis, p1, p2, (0, 255, 255), 3)
    else:
        slope = None
        print("\nslot edge not fitted: too few consistent edge pixels in the ROI.")

    if args.rack_corner:
        cx, cy = (int(v) for v in args.rack_corner.split(","))
        horizontal = spring_centre[0] - cx
        vertical = cy - spring_centre[1]
        print(f"\nrack corner {(cx, cy)} supplied, so the full error follows")
        print(f"  horizontal offset : {horizontal} px")
        print(f"  vertical offset   : {vertical} px  "
              f"(sign flipped, image rows increase downwards)")

        from config import (FINE_HORIZONTAL_WINDOW_PX, FINE_VERTICAL_WINDOW_PX,
                            COARSE_HORIZONTAL_WINDOW_PX, COARSE_VERTICAL_WINDOW_PX)
        vw, hw = ((COARSE_VERTICAL_WINDOW_PX, COARSE_HORIZONTAL_WINDOW_PX)
                  if args.stage == "coarse"
                  else (FINE_VERTICAL_WINDOW_PX, FINE_HORIZONTAL_WINDOW_PX))
        dx = "No Move" if hw[0] <= horizontal <= hw[1] else (
            "Move Left" if horizontal < hw[0] else "Move Right")
        dy = "No Move" if vw[0] <= vertical <= vw[1] else (
            "Move Down" if vertical < vw[0] else "Move Up")
        print(f"  target windows    : vertical {vw}, horizontal {hw}")
        print(f"  commanded         : dx={dx}, dy={dy}")

        cv2.circle(vis, (cx, cy), 10, (0, 0, 255), -1)
        cv2.line(vis, (cx, cy), spring_centre, (255, 255, 255), 2)

        if slope is not None and args.rack_slope is not None:
            import math
            ang = math.degrees(math.atan(
                (slope - args.rack_slope) / (1 + slope * args.rack_slope)))
            from config import ANGLE_TOLERANCE_DEG
            rot = ("No Rotate" if abs(ang) <= ANGLE_TOLERANCE_DEG
                   else "Rotate Clockwise" if ang > 0 else "Rotate Counter Clockwise")
            print(f"  edge-to-edge angle: {ang:+.3f} deg "
                  f"(tolerance {ANGLE_TOLERANCE_DEG})")
            print(f"  commanded         : {rot}")

    cv2.imwrite(args.out, vis)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
