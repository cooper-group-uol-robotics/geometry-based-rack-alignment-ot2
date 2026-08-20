"""
SMB share access from the OT-2.

The OT-2 reads its liquid-handling config and writes captured images through
a Windows share on the controller PC. Credentials come from the environment
so nothing sensitive ends up in the repository.

Set these on the OT-2 before starting the experiment server:

    export SMB_USERNAME=...
    export SMB_PASSWORD=...
    export SMB_CLIENT_NAME=...     NetBIOS name of the OT-2
    export SMB_SERVER_NAME=...     NetBIOS name of the controller PC
    export SMB_SERVER_IP=...       controller PC address on the direct link
    export SMB_SERVICE_NAME=...    name of the shared folder
"""

import os
import tempfile

import pandas as pd
from smb.SMBConnection import SMBConnection
from smb.smb_structs import OperationFailure

USERNAME = os.environ.get("SMB_USERNAME", "")
PASSWORD = os.environ.get("SMB_PASSWORD", "")
MY_NAME = os.environ.get("SMB_CLIENT_NAME", "")
REMOTE_NAME = os.environ.get("SMB_SERVER_NAME", "")
REMOTE_IP = os.environ.get("SMB_SERVER_IP", "")
SERVICE_NAME = os.environ.get("SMB_SERVICE_NAME", "DriveSMB")

# 139 is SMB over NetBIOS, which is what the direct ethernet link uses.
PORT = int(os.environ.get("SMB_PORT", "139"))


def smb_connect():
    """Open a connection to the share. Raises if it cannot be established."""
    missing = [name for name, value in [
        ("SMB_USERNAME", USERNAME),
        ("SMB_PASSWORD", PASSWORD),
        ("SMB_CLIENT_NAME", MY_NAME),
        ("SMB_SERVER_NAME", REMOTE_NAME),
        ("SMB_SERVER_IP", REMOTE_IP),
    ] if not value]
    if missing:
        raise RuntimeError(f"SMB settings not configured: {', '.join(missing)}")

    connection = SMBConnection(
        username=USERNAME,
        password=PASSWORD,
        my_name=MY_NAME,
        remote_name=REMOTE_NAME,
        use_ntlm_v2=True,
    )
    assert connection.connect(ip=REMOTE_IP, port=PORT, timeout=10), \
        "SMB connection not established"
    return connection


def smb_store_file(connection, remote_path="/test_file.txt", local_path=None):
    """Upload a local file to the share."""
    with open(local_path, "rb") as file_obj:
        connection.storeFile(SERVICE_NAME, remote_path, file_obj)


def smb_retrieve_file(connection, remote_path="/test_file.txt", local_path=None):
    """Download a file from the share to a local path."""
    with open(local_path, "wb") as file_obj:
        connection.retrieveFile(SERVICE_NAME, remote_path, file_obj)


def smb_retrieve_csv(connection, remote_path="/test.csv"):
    """Read a CSV straight off the share into a dataframe."""
    with tempfile.NamedTemporaryFile() as tmp:
        connection.retrieveFile(SERVICE_NAME, remote_path, tmp)
        tmp.seek(0)
        return pd.read_csv(tmp.name)


def smb_file_exists(connection, remote_path):
    """Return True if a path exists on the share."""
    try:
        connection.getAttributes(SERVICE_NAME, remote_path)
        return True
    except OperationFailure:
        return False
