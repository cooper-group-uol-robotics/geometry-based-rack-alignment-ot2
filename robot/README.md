# Robot PC

Drives the Franka arm and the wrist-mounted RealSense, and runs the
alignment. This is where the work of the project actually happens.

## Install

```bash
conda create -n robot python=3.10
conda activate robot
pip install -r requirements.txt
```

Inverse kinematics needs a second environment, because roboticstoolbox and
the Franka driver do not coexist:

```bash
conda create -n ik python=3.10
conda activate ik
pip install -r requirements-ik.txt
```

Then point `IK_PYTHON_BIN` at that second interpreter in your `.env`.

## Before the first run

1. Copy `../.env.example` to `../.env` and fill it in.
2. Check `config.py`. Everything site-specific lives there: the hand-eye
   transform, the slot offsets, the alignment target windows, the crop
   regions. The values committed here are for one particular cell.
3. Re-teach the joint waypoints. `control/holding_area.py` holds the trolley
   positions and the top of `rack_exchange_server.py` holds the transit poses.
   These were taught by hand and will not match another setup.
4. Confirm the vision servers are reachable.

## Run

```bash
conda activate robot
python rack_exchange_server.py
```

The arm moves to home on startup, then the server waits for the controller.

```
POST /prepare_racks   {"round": 1, "total_rounds": 4}
POST /cleanup_racks   {"total_rounds": 4}
GET  /health
```

Both POST endpoints return immediately and do the work in a background
thread, calling back to the controller on `/racks_ready` or
`/cleanup_complete` when finished. A round takes roughly 30 minutes.

`SKIP_INITIAL_POPULATION` at the top of `rack_exchange_server.py` skips the
round 1 loading when the deck has already been filled by hand. Leave it
`False` for a normal run.

## How alignment works

The rack reference is extracted **once**, before the robot enters the OT-2,
while it holds the rack against the plain background board. Because the
camera is on the wrist and moves with the rack, that reference stays valid
for the whole placement, provided the rack does not slip in the gripper.

Inside the OT-2 there are two passes:

**Stage 1**, about 100 mm above the slot. Enough clearance to move freely.
The spring is searched for in a cropped region, because at this height the
field of view includes neighbouring slots and would otherwise pick up the
wrong spring. Corrections use the larger step size while the error is well
outside the target window.

**Stage 2**, about 10 mm above the slot, still out of contact. The whole
frame goes to the detector now, since only the target slot is visible. The
shorter camera distance increases the image scale, so smaller residual
errors can be resolved. Smaller steps, tighter windows.

Insertion happens only when both the translation and the rotation conditions
are satisfied at stage 2.

Two behaviours are worth knowing about:

- If the spring is not found, the robot moves **down** rather than giving up.
  The usual cause is the held rack hiding the spring, and lowering brings it
  back into view. Stage 1 also restarts from scratch rather than aborting.
- If stage 2 runs out of attempts, the rack is placed best-effort and the
  function returns `False`. This happens when the measured point sits on a
  decision boundary and oscillates. The placement is **not** a success and
  should be checked; the return value is there so it can be recorded as such.

## Tuning

Almost everything is in `config.py`.

The alignment target windows are the ones people get wrong first. The rack
corner and the spring are different physical features, so they do not
coincide when the rack is correctly seated. The target is a non-zero offset.
Measure it from images of racks you have seated correctly by hand, at both
heights, and put the resulting pixel ranges in `COARSE_*_WINDOW_PX` and
`FINE_*_WINDOW_PX`.

`ANGLE_TOLERANCE_DEG` is 0.3 degrees. Tightening it much further makes the
controller chase noise in the fitted slopes without improving insertion.

## Checking the spring detector

```bash
python tools/test_spring_detector.py path/to/frame.png
```

Use a frame taken at the close-range height. The annotated result is written
next to the input.
