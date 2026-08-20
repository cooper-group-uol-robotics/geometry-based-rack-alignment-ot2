"""
Regression tests for the perception code.

    python tests/test_perception.py            check against the baseline
    python tests/test_perception.py --update   record a new baseline

Runs each detector on the images in examples/images and compares against
tests/baseline.json. The point is not to prove the method is correct, the
thesis experiments do that, but to catch a refactor quietly changing a result.

Rack images are discovered by name (anything starting rack_on), so adding or
renaming one just means running --update again. Anything needing SAM 3 is
skipped when the server is not up, so this works offline.

The RANSAC path is not seeded and moves a few pixels between runs, so it is
compared within a tolerance. The gradient path is deterministic.
"""

import glob
import json
import os
import sys

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "robot"))
IMAGES = os.path.join(REPO, "examples", "images")
BASELINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline.json")

CORNER_TOL_PX = 12
SLOPE_TOL = 0.006

UPDATE = "--update" in sys.argv
results = {}
passed, failed, skipped = [], [], []


def rack_images():
    return sorted(os.path.basename(p)
                  for p in glob.glob(os.path.join(IMAGES, "rack_on*.png")))


def record(key, value):
    results[key] = value


def compare(baseline):
    """Check every recorded value against the baseline."""
    for key, got in sorted(results.items()):
        want = baseline.get(key)
        if want is None:
            print(f"  [new ] {key:<46} {got}   not in baseline")
            skipped.append(key)
            continue
        tol = SLOPE_TOL if "slope" in key else CORNER_TOL_PX
        if isinstance(want, (int, float)) and not isinstance(want, bool):
            ok = abs(got - want) <= tol
        elif isinstance(want, list):
            ok = all(abs(a - b) <= tol for a, b in zip(got, want))
        else:
            ok = got == want
        (passed if ok else failed).append(key)
        print(f"  [{'ok  ' if ok else 'FAIL'}] {key:<46} {got}"
              + ("" if ok else f"   expected {want} +-{tol}"))


def skip(name, why):
    skipped.append(name)
    print(f"  [skip] {name:<46} {why}")


def run_gradient():
    from perception.rack_edge_gradient import detect_rack_bottom_edge_gradient
    for fname in rack_images():
        img = cv2.imread(os.path.join(IMAGES, fname))
        if img is None:
            continue
        corner = detect_rack_bottom_edge_gradient(img, annotate=False)[0]
        record(f"gradient/{fname}", list(corner) if corner else None)


def run_spring_and_slot_edge():
    try:
        from ultralytics import YOLO
    except ImportError:
        skip("spring", "ultralytics not installed")
        return

    from config import COARSE_SPRING_CROP, SPRING_MODEL_PATH
    if not os.path.exists(SPRING_MODEL_PATH) or \
            os.path.getsize(SPRING_MODEL_PATH) < 1_000_000:
        skip("spring", "model missing or a Git LFS pointer")
        return
    img = cv2.imread(os.path.join(IMAGES, "rack_above_slot.png"))
    if img is None:
        skip("spring", "rack_above_slot.png missing")
        return

    crop = COARSE_SPRING_CROP
    H, W = img.shape[:2]
    region = img[crop["top"]:H - crop["bottom"], crop["left"]:W - crop["right"]]
    result = YOLO(SPRING_MODEL_PATH).predict(region, verbose=False)[0]

    boxes = result.boxes.xyxy.cpu().numpy()
    record("spring/detections", int(len(boxes)))
    if not len(boxes):
        return

    best = int(np.argmax(result.boxes.conf.cpu().numpy()))
    x1, y1, x2, y2 = boxes[best].astype(int) + np.array(
        [crop["left"], crop["top"], crop["left"], crop["top"]])
    record("spring/centre", [int((x1 + x2) // 2), int((y1 + y2) // 2)])

    from perception.slot_edge import get_edge_line_debug
    info, _ = get_edge_line_debug(img, result, crop["left"], crop["top"],
                                  crop["right"], crop["bottom"])
    record("slot_edge/fitted", bool(info["success"]))
    if info["success"]:
        record("slot_edge/slope", round(float(info["slope"]), 6))


def run_segmented():
    import base64
    import io

    import requests
    from config import (RACK_CROP_BOTTOM, RACK_CROP_LEFT, RACK_CROP_RIGHT,
                        RACK_CROP_TOP, SEGMENTATION_URL)
    try:
        requests.get(f"{SEGMENTATION_URL}/health", timeout=3)
    except Exception:
        skip("segmented", f"{SEGMENTATION_URL} not reachable")
        return

    from PIL import Image

    from perception.rack_edge import detect_rack_bottom_edge_from_image

    for fname in rack_images():
        img = cv2.imread(os.path.join(IMAGES, fname))
        if img is None:
            continue
        buf = io.BytesIO()
        Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(buf, format="PNG")
        r = requests.post(f"{SEGMENTATION_URL}/process_image",
                          json={"image": base64.b64encode(buf.getvalue()).decode()},
                          timeout=60).json()
        if not r.get("success"):
            skip(f"segmented/{fname}", "segmentation failed")
            continue
        seg = cv2.cvtColor(
            np.array(Image.open(io.BytesIO(base64.b64decode(r["image"])))),
            cv2.COLOR_RGB2BGR)
        corner = detect_rack_bottom_edge_from_image(
            seg, crop_top=RACK_CROP_TOP, crop_bottom=RACK_CROP_BOTTOM,
            crop_left=RACK_CROP_LEFT, crop_right=RACK_CROP_RIGHT,
            notify=False)[0]
        record(f"segmented/{fname}", list(corner) if corner else None)


def run_deck_feature():
    import base64

    import requests
    from config import (DECK_FEATURE_LONG_M, DECK_FEATURE_PROMPT,
                        DECK_FEATURE_SHORT_M, DECK_POSE_URL)
    try:
        requests.get(f"{DECK_POSE_URL}/health", timeout=3)
    except Exception:
        skip("deck_feature", f"{DECK_POSE_URL} not reachable")
        return
    img = cv2.imread(os.path.join(IMAGES, "deck_feature.png"))
    if img is None:
        skip("deck_feature", "deck_feature.png missing")
        return

    _, rgb = cv2.imencode(".png", img)
    _, depth = cv2.imencode(".png", np.zeros(img.shape[:2], np.uint16))
    r = requests.post(f"{DECK_POSE_URL}/pose", json={
        "rgb": base64.b64encode(rgb.tobytes()).decode(),
        "depth": base64.b64encode(depth.tobytes()).decode(),
        "camera_params": {"fx": 1380.0, "fy": 1380.0, "cx": 960.0,
                          "cy": 540.0, "depth_scale": 0.001},
        "prompt": DECK_FEATURE_PROMPT,
        "real_width_m": DECK_FEATURE_LONG_M,
        "real_height_m": DECK_FEATURE_SHORT_M,
        "return_images": False}, timeout=60).json()

    record("deck_feature/detected", bool(r.get("success")))
    if r.get("success"):
        info = r["info"]
        record("deck_feature/aspect", round(info["detected_aspect_ratio"], 3))
        record("deck_feature/reprojection_px", round(info["reprojection_error_px"], 3))
        record("deck_feature/distance_m", round(info["distance_m"], 4))


if __name__ == "__main__":
    print(f"images: {', '.join(rack_images())}\n")
    run_gradient()
    run_spring_and_slot_edge()
    run_segmented()
    run_deck_feature()

    if UPDATE:
        with open(BASELINE, "w") as f:
            json.dump(results, f, indent=2, sort_keys=True)
        print(f"\nwrote {len(results)} values to {os.path.relpath(BASELINE, REPO)}")
        for k, v in sorted(results.items()):
            print(f"  {k:<46} {v}")
        sys.exit(0)

    if not os.path.exists(BASELINE):
        sys.exit(f"no baseline yet. Run: python {sys.argv[0]} --update")

    compare(json.load(open(BASELINE)))
    print(f"\n{len(passed)} passed, {len(failed)} failed, {len(skipped)} skipped")
    if failed:
        print("failed: " + ", ".join(failed))
        sys.exit(1)
