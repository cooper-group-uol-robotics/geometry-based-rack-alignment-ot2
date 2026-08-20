"""
Train the retaining-spring detector.

The spring is the slot-side reference point for translational alignment, so
it has to be found in every frame of the alignment loop, on any of the six
reachable slots, with the held rack casting a shadow over it. Template
matching was not stable enough for that, hence a small instance-segmentation
model.

One class, 'spring'. The dataset is deliberately small: images were captured
at the fine-alignment height, where the field of view is tight enough that
only the target slot's spring is in frame, across the four evaluated rack
types and a range of rack positions, lighting and partial occlusion.
Augmentation covers the rest.

Only the bounding-box centre of the prediction is used downstream. The mask
is trained anyway because segmentation gives a tighter box than detection
alone when the spring is half-shadowed.

    python training/train_spring_detector.py --data path/to/data.yaml

The result goes to runs/segment/<name>/weights/best.pt. Copy it to
models/spring_yolov9c_seg.pt, or point SPRING_MODEL_PATH at it.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

# 960 rather than the usual 640: the spring is a small, low-contrast object
# and the extra resolution is what makes the box centre stable enough to
# drive a millimetre-scale correction.
IMAGE_SIZE = 960
EPOCHS = 100
BATCH = 4
BASE_WEIGHTS = "yolov9c-seg.pt"


def train(data_yaml, epochs=EPOCHS, imgsz=IMAGE_SIZE, batch=BATCH,
          weights=BASE_WEIGHTS, name="spring_yolov9c_seg"):
    model = YOLO(weights)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        name=name,
        # The validation split is held out unaugmented, so val numbers are
        # read on real frames rather than on transformed copies.
        val=True,
    )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True,
                   help="dataset yaml (one class: spring)")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--weights", default=BASE_WEIGHTS)
    p.add_argument("--name", default="spring_yolov9c_seg")
    a = p.parse_args()

    data = Path(a.data)
    if not data.exists():
        raise SystemExit(f"dataset yaml not found: {data}")

    train(data, a.epochs, a.imgsz, a.batch, a.weights, a.name)
    print(f"\nweights: runs/segment/{a.name}/weights/best.pt")
    print("copy to models/spring_yolov9c_seg.pt to use it")


if __name__ == "__main__":
    main()
