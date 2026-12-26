import numpy as np
from spatialmath import Twist2

# robot frame R: +x forwards, +y left, +z up
# wheel frame K: +x is rolling direction, +y left, +z up

theta_RKs = np.radians((-90, 30, 150))  # 0 degrees forward (+x), CCW toward left (+y)
t_Kxs_R = np.stack((np.cos(theta_RKs), np.sin(theta_RKs)), axis=1) # shape (n_wheels=3, n_dims=2)

dist_RoKs = np.array((5, 7, 7)) # wheel distances from robot center

J_wheels = np.hstack((t_Kxs_R, dist_RoKs[:, None]))
    # Jacobian mapping robot-frame velocity twist -> linear wheel speeds

def velocity_to_wheel_speeds(V_WR_R: Twist2):
    return J_wheels @ V_WR_R.S

VOLTAGE = 12
Ks = 0.2
Kv = 3.0
Ka = 0

def wheel_speeds_to_powers(wheel_speeds):
    # TODO feedforward

    # for now, just scale max to POWER
    POWER = 0.3

    wheel_powers = np.array(wheel_speeds, dtype=float, copy=True)

    max_wheel_speed = np.max(np.abs(wheel_powers))
    if max_wheel_speed != 0:
        wheel_powers /= max_wheel_speed

    wheel_powers *= POWER

    return wheel_powers



def velocity_to_wheel_powers(V_WR_R: Twist2):
    return wheel_speeds_to_powers(velocity_to_wheel_speeds(V_WR_R))