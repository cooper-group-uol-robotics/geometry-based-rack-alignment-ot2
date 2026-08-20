"""
Colour-marker rack reference: the baseline the geometric method replaced.

A small red dot is painted on the lower edge of the rack, roughly where the
retaining spring sits once the rack is seated. Its centroid becomes the
rack-side reference point, and alignment then reduces to driving that point
to a fixed offset from the spring, exactly as in the geometric method. Only
the rack-side reference differs.

It works, and it is the simplest thing that does. It is kept here because the
chapter reports it as the comparison against which the rack-corner method is
measured, not because it is recommended. Three things go wrong with it in
practice:

  - the labware has to be painted, which is not an option for shared or
    disposable consumables, and the dot has to be reapplied and re-measured
    every time it wears
  - the paint fades, smears and comes off in cleaning
  - HSV detection is unreliable inside the OT-2, where neighbouring racks cast
    shadows and the plastic throws specular highlights, and it fails most
    often near convergence, where the corrections matter most

A single hue threshold also has to cover everything from the opaque black tip
rack to the transparent 96-well plate, which is asking a lot of one number.

See robot/perception/rack_edge.py for the method that replaced this.
"""

import cv2
import numpy as np

# Red wraps around the end of OpenCV's 0-180 hue scale, so it needs two bands
# rather than one. Saturation and value floors drop the dark and washed-out
# pixels that would otherwise creep in from shadow and glare.
HUE_BAND_LOW = (0, 35)
HUE_BAND_HIGH = (160, 180)
MIN_SATURATION = 60
MIN_VALUE = 60

MORPH_KERNEL = np.ones((3, 3), np.uint8)

# Anything smaller than this is a speck of glare rather than the marker.
MIN_MARKER_AREA_PX = 20


def marker_mask(image_bgr):
    """
    Binary mask of the red marker.

    Opening removes isolated pixels picked up from highlights; the dilation
    afterwards puts back the edge the opening ate, so the centroid does not
    drift towards whichever side happened to survive.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    low = cv2.inRange(
        hsv,
        np.array([HUE_BAND_LOW[0], MIN_SATURATION, MIN_VALUE]),
        np.array([HUE_BAND_LOW[1], 255, 255]),
    )
    high = cv2.inRange(
        hsv,
        np.array([HUE_BAND_HIGH[0], MIN_SATURATION, MIN_VALUE]),
        np.array([HUE_BAND_HIGH[1], 255, 255]),
    )
    mask = cv2.bitwise_or(low, high)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, MORPH_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, MORPH_KERNEL)
    return mask


def find_marker_centre(image_bgr, min_area=MIN_MARKER_AREA_PX):
    """
    Return the marker centroid as (x, y) in image pixels, or None.

    The largest external contour wins. On a clean image there is only one
    candidate; when there are several the others are glare, which is always
    smaller than the painted dot.

    None means the caller should not attempt a correction from this frame.
    The usual cause is the held rack shadowing its own marker, which clears
    once the rack moves.
    """
    mask = marker_mask(image_bgr)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area:
        return None

    moments = cv2.moments(largest)
    if moments["m00"] == 0:
        return None

    x = int(moments["m10"] / moments["m00"])
    y = int(moments["m01"] / moments["m00"])
    return x, y


def draw_marker(image_bgr, centre, colour=(0, 0, 255)):
    """Mark the detected centroid, for the debug images."""
    out = image_bgr.copy()
    if centre is not None:
        cv2.circle(out, centre, 6, colour, -1)
        cv2.circle(out, centre, 12, colour, 2)
    return out


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("usage: python -m baseline.colour_marker <image> [out.png]")
        raise SystemExit(2)

    image = cv2.imread(sys.argv[1])
    if image is None:
        print(f"could not read {sys.argv[1]}")
        raise SystemExit(1)

    centre = find_marker_centre(image)
    if centre is None:
        print("no marker found")
        raise SystemExit(1)

    print(f"marker centre: x={centre[0]} y={centre[1]}")
    if len(sys.argv) > 2:
        cv2.imwrite(sys.argv[2], draw_marker(image, centre))
        print(f"wrote {sys.argv[2]}")
