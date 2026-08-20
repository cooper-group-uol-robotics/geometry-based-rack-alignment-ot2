# OT-2

Runs on the OT-2's own Raspberry Pi, not on the controller PC.

## Install

Copy `experiment_server.py`, `titration_protocol.py` and `smb_client.py` onto
the robot. `titration_protocol.py` and `smb_client.py` go in the `utils`
package next to the notebooks; `experiment_server.py` sits beside it.

```bash
scp experiment_server.py root@<ot2-address>:/var/lib/jupyter/notebooks/
scp titration_protocol.py smb_client.py root@<ot2-address>:/var/lib/jupyter/notebooks/utils/
```

## Run

Over SSH. Use `screen` so the process survives the connection dropping,
which matters for a 6.5 hour experiment:

```bash
ssh root@<ot2-address>
export SMB_USERNAME=... SMB_PASSWORD=... SMB_SERVER_IP=...
screen -S experiment
python experiment_server.py
```

`Ctrl+A` then `D` detaches. `screen -r experiment` reattaches later.

Set `CONTROLLER_HOST` and the `SMB_*` variables before starting. Credentials
are read from the environment and are deliberately not in the code.

## Notes

Homing between rounds goes through the OT-2's HTTP API rather than opening a
second `ProtocolContext`. Creating a second context in the same process
shares the hardware controller singleton with the first, and by the third
invocation the motion driver's state has drifted enough that the first move
of the next round hangs silently. Using HTTP avoids creating that second
context at all.

`run_opentron_h2o2` takes a round number, which shifts tip pickup by three
columns per round so the shared 300 ul rack in slot 11 lasts all four rounds,
and selects the water reservoir for that round.

## Dependencies on the OT-2

The OT-2 cannot pip install, so two libraries have to be placed on it by hand:

- `pysmb`, for the shared folder
- `tqdm`

Copy them into `/var/lib/jupyter/notebooks/` next to the scripts, or install
them if your OT-2 image allows it. They are not included in this repository
because they are unmodified third-party packages.

`labware/` holds the custom labware definitions the protocol loads, including
`azenta_12_reservoir_2100ul`, which is not part of the stock Opentrons set.
Add them through the Opentrons app, or place them where the protocol expects
custom definitions.

`config_files/` holds the deck and transfer configuration templates. During a
run the controller writes the live versions to the shared folder; these are
the starting point and a reference for the expected structure.
