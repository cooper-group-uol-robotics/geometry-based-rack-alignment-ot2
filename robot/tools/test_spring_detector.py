"""
Quick check of the retaining-spring detector on a single image.

Run this after changing the model or the camera setup, to confirm the
detector still fires on a frame taken at the close-range alignment height.

    python tools/test_spring_detector.py path/to/frame.png

The annotated result is written next to the input with a _detected suffix.
"""

import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import SPRING_CONF_THRESHOLD, SPRING_MODEL_PATH  # noqa: E402


def main(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise SystemExit(f"Could not read {image_path}")

    model = YOLO(SPRING_MODEL_PATH)
    result = model.predict(image, verbose=False)[0]

    if result.boxes is None or len(result.boxes) == 0:
        print("No spring detected.")
        return

    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()

    for box, conf in zip(boxes, confs):
        x1, y1, x2, y2 = box.astype(int)
        centre = ((x1 + x2) // 2, (y1 + y2) // 2)
        accepted = conf >= SPRING_CONF_THRESHOLD
        colour = (0, 255, 0) if accepted else (0, 165, 255)

        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
        cv2.circle(image, centre, 6, colour, -1)
        cv2.putText(image, f"{conf:.2f}", (x1, max(y1 - 8, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)

        print(f"spring at {centre}, confidence {conf:.3f}, "
              f"{'accepted' if accepted else 'below threshold'}")

    out_path = Path(image_path).with_name(Path(image_path).stem + "_detected.png")
    cv2.imwrite(str(out_path), image)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python tools/test_spring_detector.py <image>")
    main(sys.argv[1])
