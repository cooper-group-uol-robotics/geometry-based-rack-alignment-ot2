"""
RealSense capture helper for plate imaging.

From the HTE robotic titration workstation by Yuan Li,
https://github.com/yuanlee0325/HTE-robotic-titration-using-computer-vision
MIT License, Copyright (c) 2025 Yuan Li. See LICENSE-HTE-upstream.
"""

###############################################
##      Open CV and Numpy integration        ##
###############################################

import pyrealsense2 as rs
import numpy as np
import cv2
import os
import time
from datetime import datetime


def start_realsense(fname='polymer_2_spectral_measurements_',
                    folder='data',
                    frame_interval=60,  # in seconds
                    stop=2,             # stop in hours
                    take_image=False,
                    sensitivity=10):
    """
    Capture colour frames from an Intel RealSense camera and save them to disk.

    NOTE: All cv2.imshow / cv2.namedWindow / cv2.waitKey / cv2.destroyAllWindows
    calls have been removed.  Those OpenCV HighGUI functions must be called from
    the main thread on Windows.  This function is always called from Thread A
    (a background thread) inside the OT-2 controller, so using HighGUI caused
    two problems:
        1. Round 1: the window appeared but cv2.waitKey() behaved unpredictably.
        2. Round 2+: after cv2.destroyAllWindows() was called in the round-1
           finally block, the HighGUI subsystem could not be re-initialised from
           a background thread.  cv2.imshow() silently did nothing and
           cv2.waitKey() returned immediately, so the capture loop exited at
           count==0 — no images were ever saved.

    The live preview window is not needed for the experiment; images are saved
    to disk via cv2.imwrite().  Removing the GUI calls makes the function safe
    to call from any thread, any number of times.
    """
    # Configure depth and color streams
    pipeline = rs.pipeline()
    config = rs.config()

    # Get device product line for setting a supporting resolution
    pipeline_wrapper = rs.pipeline_wrapper(pipeline)
    pipeline_profile = config.resolve(pipeline_wrapper)
    device = pipeline_profile.get_device()
    device_product_line = str(device.get_info(rs.camera_info.product_line))

    found_rgb = False
    for s in device.sensors:
        if s.get_info(rs.camera_info.name) == 'RGB Camera':
            found_rgb = True
            break
    if not found_rgb:
        print("The demo requires Depth camera with Color sensor")
        return  # changed from exit(0) — exit() kills the whole process from a thread

    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    if device_product_line == 'L500':
        config.enable_stream(rs.stream.color, 960, 540, rs.format.bgr8, 30)
    else:
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

    # Start streaming
    pipeline.start(config)

    # Set camera exposure (sensitivity)
    sensor = pipeline.get_active_profile().get_device().query_sensors()[1]
    sensor.set_option(rs.option.exposure, sensitivity)

    try:
        count = 0
        old_t = 0
        count_dummy = 0
        frame_interval = int(100 / 3.33 * frame_interval)
        stop = int(stop * (60 * 60) * int(100 / 3.33))

        while True:
            # Wait for a coherent pair of frames: depth and color
            frames = pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            # Convert images to numpy arrays
            color_image = np.asanyarray(color_frame.get_data())

            # Save image at every frame_interval
            if count % frame_interval == 0:
                new_t = time.time()
                path = os.path.join(folder, fname + str(count_dummy) + '.jpg')
                if take_image:
                    cv2.imwrite(path, color_image)
                print('time elapsed: ', new_t - old_t)
                old_t = new_t
                count_dummy += 1

            # Stop when the requested duration has elapsed
            # REMOVED: cv2.waitKey() check — unsafe from background threads and
            # caused immediate loop exit in round 2+ after destroyAllWindows().
            if count == stop:
                break

            count += 1

    finally:
        # Always release the camera so the next round can open it cleanly
        pipeline.stop()
        # REMOVED: cv2.destroyAllWindows() — no windows are opened any more,
        # and calling it from a background thread corrupted the HighGUI state
        # for all subsequent rounds.


if __name__ == "__main__":
    print("running!")
    os.chdir("data")
    start_realsense()