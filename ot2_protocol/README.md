# OT-2

Runs on the OT-2 Raspberry Pi.

## Installation

```bash
scp experiment_server.py root@<ot2-address>:/var/lib/jupyter/notebooks/
scp titration_protocol.py smb_client.py root@<ot2-address>:/var/lib/jupyter/notebooks/utils/
```

`pysmb` and `tqdm` are required and are copied to
`/var/lib/jupyter/notebooks/` if they cannot be installed on the OT-2.
Custom labware definitions (`labware/`, including
`azenta_12_reservoir_2100ul`) are added through the Opentrons App.
`config_files/` contains templates of the deck and transfer configuration;
the controller writes the configuration used in each run to the SMB share.

## Running

```bash
ssh root@<ot2-address>
export CONTROLLER_HOST=... SMB_USERNAME=... SMB_PASSWORD=... SMB_SERVER_IP=...
screen -S experiment
python experiment_server.py
```

## Implementation notes

- Between rounds the OT-2 is homed through its HTTP API instead of a second
  `ProtocolContext` in the same process, which caused motion to stall in
  later rounds.
- `run_opentron_h2o2` takes the round number, which selects three columns of
  the shared 300 uL tip rack (slot 11) and the water reservoir for that round.
