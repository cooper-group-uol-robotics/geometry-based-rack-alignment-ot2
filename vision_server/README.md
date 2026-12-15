# Vision PC

Flask servers for SAM 3 segmentation and SAM-6D pose estimation. A GPU is
required. The servers must be running before the robot server is started.

| Server | Port | Function |
| --- | --- | --- |
| `background_segmentation_server.py` | 5001 | removes the background around the held labware (SAM 3, prompt `background`) |
| `deck_pose_server.py` | 4001 | segments the recessed deck feature (SAM 3, prompt `rounded rectangle`) and estimates its pose with IPPE PnP |
| `sam6d_pose_server.py` | 6000 | estimates the labware pose on the trolley for the pose-estimated grasp (SAM-6D) |

Hosts and ports can be changed with `SEGMENTATION_HOST`, `SEGMENTATION_PORT`,
`DECK_POSE_HOST`, `DECK_POSE_PORT` and `SAM6D_PORT`.

## SAM 3 servers

Install SAM 3 from its repository, then:

```bash
conda create -n vision python=3.10
conda activate vision
pip install -r requirements.txt
python background_segmentation_server.py
python deck_pose_server.py
curl http://localhost:5001/health
curl http://localhost:4001/health
```

`deck_pose_server.py` returns the 4x4 feature pose and its reprojection
error. The feature dimensions (104 mm x 28 mm) are set in the script.

## SAM-6D server

SAM-6D is not included. Install it from
https://github.com/JiehongLin/SAM-6D in a separate environment, together with
inference scripts for custom objects that read a single RGB-D frame and print
the estimated 4x4 pose
(`Instance_Segmentation_Model_Chem/run_inference_custom_chemistry.py` and
`Pose_Estimation_Model_Chem/run_inference_custom_chemistry.py`, adapted from
the SAM-6D custom-data demo). For each labware type `<name>` (`black`,
`blue`, `white`, `reservoir`), provide:

- the CAD model in millimetres, `$SAM6D_DATA_DIR/<name>_rack.ply`;
- templates rendered with the SAM-6D renderer, `$SAM6D_DATA_DIR/<name>_rack/templates`;
- the colour-camera intrinsics at 640x480, `$SAM6D_CAMERA_JSON`.

```bash
export SAM6D_ROOT=/path/to/SAM-6D SAM6D_DATA_DIR=/path/to/labware SAM6D_PYTHON=/path/to/sam6d-env/bin/python
python sam6d_pose_server.py
```

The server is called by `robot/control/pose_estimated_grasp.py`.
