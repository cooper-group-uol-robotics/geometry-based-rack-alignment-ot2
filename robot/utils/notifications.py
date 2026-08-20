"""
Slack notifications for run monitoring.

Used to watch a long unattended run from a phone. Entirely optional: if
SLACK_BOT_TOKEN is not set, every call here becomes a print and the rest of
the system carries on unchanged.
"""

import os
import tempfile

import cv2
import numpy as np

try:
    from slack_sdk import WebClient
except ImportError:
    WebClient = None

from config import SLACK_BOT_TOKEN, SLACK_CHANNEL_ID

_client = None
if SLACK_BOT_TOKEN and SLACK_CHANNEL_ID and WebClient is not None:
    _client = WebClient(token=SLACK_BOT_TOKEN)


def enabled():
    return _client is not None


def send_message(text):
    """Post a plain text message."""
    if _client is None:
        print(f"[notify] {text}")
        return
    try:
        _client.chat_postMessage(channel=SLACK_CHANNEL_ID, text=text)
    except Exception as exc:
        print(f"[notify] failed to send message: {exc}")


def send_image(image_or_path, title="", comment=""):
    """Post an image, given either a file path or a BGR numpy array."""
    if _client is None:
        print(f"[notify] {title} {comment}")
        return

    temp_path = None
    try:
        if isinstance(image_or_path, np.ndarray):
            handle, temp_path = tempfile.mkstemp(suffix=".png")
            os.close(handle)
            cv2.imwrite(temp_path, image_or_path)
            path = temp_path
        else:
            path = image_or_path

        _client.files_upload_v2(
            channels=[SLACK_CHANNEL_ID],
            file=path,
            title=title,
            initial_comment=comment,
        )
    except Exception as exc:
        print(f"[notify] failed to send image: {exc}")
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
