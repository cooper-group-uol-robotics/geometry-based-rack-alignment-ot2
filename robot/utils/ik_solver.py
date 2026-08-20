"""
Inverse kinematics helper, run as a separate process.

roboticstoolbox and the Franka driver need different environments, so this
runs in its own interpreter and communicates through argv and stdout rather
than being imported. Point IK_PYTHON_BIN in config.py at that interpreter.

    python ik_solver.py <16 numbers for T, row-major> <7 numbers for q_start>

Prints the seven joint values on success, or IK_FAIL and exit code 1.
"""

import sys
import numpy as np
import roboticstoolbox as rtb
import spatialmath as sm

# argv: 16 numbers for T (row-major) + 7 numbers for q_start
data = np.array(list(map(float, sys.argv[1:])))
T_flat = data[:16]
q_start = data[16:]

T_mat = T_flat.reshape(4, 4)
T_goal = sm.SE3(T_mat)

try:
    robot = rtb.models.ETS.Panda()
except Exception:
    robot = rtb.models.DH.Panda()

def solve_ik(T, q0):
    sol = robot.ikine_LM(T, q0=q0, ilimit=300, slimit=150, tol=1e-6)
    if sol.success:
        return sol.q
    sol = robot.ikine_LM(T, q0=q0, mask=[1, 1, 1, 0, 0, 1],
                         ilimit=300, slimit=150, tol=1e-6)
    if sol.success:
        return sol.q
    return None

q_target = solve_ik(T_goal, q_start)

if q_target is None:
    print("IK_FAIL")
    sys.exit(1)

print(" ".join(map(str, q_target)))
