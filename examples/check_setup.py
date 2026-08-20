"""
Check the repository is usable before running anything else.

    python examples/check_setup.py

Verifies the Python packages, that the Git LFS model files came down as real
files rather than pointers, that the sample images are present, and that the
vision servers respond. Exits non-zero if anything that matters is missing.
"""

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "robot"))

OK, WARN, BAD = "ok  ", "warn", "FAIL"
problems = []


def report(state, name, detail=""):
    print(f"  [{state}] {name}{'   ' + detail if detail else ''}")
    if state == BAD:
        problems.append(name)


def check_packages():
    print("\npackages")
    required = ["cv2", "numpy", "requests"]
    optional = {"ultralytics": "spring detection",
                "sklearn": "slot edge RANSAC, falls back to fitLine without it",
                "matplotlib": "the nine-panel figure",
                "PIL": "talking to the segmentation server"}
    for m in required:
        try:
            __import__(m)
            report(OK, m)
        except ImportError:
            report(BAD, m, "required")
    for m, why in optional.items():
        try:
            __import__(m)
            report(OK, m)
        except ImportError:
            report(WARN, m, why)


def check_lfs():
    """A clone without git-lfs leaves a small text pointer in place of the
    model, and the resulting error from the loader says nothing useful."""
    print("\nmodel files")
    for rel, need in [("robot/models/spring_yolov9c_seg.pt", True),
                      ("ot2_controller/weights/unet_params_104_lr_1e-05_h2o2.pt", False)]:
        path = os.path.join(REPO, rel)
        name = os.path.basename(rel)
        if not os.path.exists(path):
            report(BAD if need else WARN, name, "missing")
            continue
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(64)
        if head.startswith(b"version https://git-lfs"):
            report(BAD if need else WARN, name,
                   f"Git LFS pointer, {size} bytes. Run: git lfs install && git lfs pull")
        elif size < 1_000_000:
            report(WARN, name, f"only {size} bytes, looks truncated")
        else:
            report(OK, name, f"{size // 1_000_000} MB")


def check_images():
    print("\nsample images")
    d = os.path.join(REPO, "examples", "images")
    if not os.path.isdir(d):
        report(BAD, "examples/images", "missing")
        return
    found = sorted(f for f in os.listdir(d) if f.endswith(".png"))
    report(OK if found else BAD, f"{len(found)} image(s)", ", ".join(found))


def check_servers():
    print("\nvision servers (only needed for the SAM 3 steps)")
    import requests
    from config import DECK_POSE_URL, SEGMENTATION_URL
    for url, name in [(SEGMENTATION_URL, "background segmentation"),
                      (DECK_POSE_URL, "deck pose")]:
        try:
            r = requests.get(f"{url}/health", timeout=3)
            loaded = r.json().get("model_loaded")
            report(OK if loaded else WARN, name,
                   f"{url}, model loaded: {loaded}")
        except Exception:
            report(WARN, name, f"{url} not reachable")


def check_config():
    print("\nconfig")
    import config as C
    if "vision-pc.local" in C.SEGMENTATION_URL:
        report(WARN, "VISION_PC_HOST", "still the placeholder, set it in .env")
    else:
        report(OK, "VISION_PC_HOST", C.VISION_PC_HOST)
    if "franka-robot.local" in C.FRANKA_HOSTNAME:
        report(WARN, "FRANKA_HOSTNAME", "still the placeholder, only matters on the robot PC")
    else:
        report(OK, "FRANKA_HOSTNAME", C.FRANKA_HOSTNAME)


if __name__ == "__main__":
    check_packages()
    check_lfs()
    check_images()
    check_config()
    check_servers()

    print()
    if problems:
        print(f"{len(problems)} problem(s): {', '.join(problems)}")
        sys.exit(1)
    print("Ready. Try:")
    print("  python examples/demo_spring_and_slot_edge.py "
          "examples/images/rack_above_slot.png")
