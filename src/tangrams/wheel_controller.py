import numpy as np
from spatialmath import Twist2

# robot frame R: +x forwards, +y left, +z up
# wheel frame K: +x is rolling direction, +y left, +z up

theta_RKs = np.radians((-90, 30, 150))  # 0 degrees forward (+x), CCW toward left (+y)
t_Kxs_R = np.stack((np.cos(theta_RKs), np.sin(theta_RKs)), axis=1) # shape (n_wheels=3, n_dims=2)

dist_RoKs = np.array((5, 7, 7)) # wheel distances from robot center

J_wheels = np.hstack((t_Kxs_R, dist_RoKs[:, None]))
    # Jacobian mapping robot-frame velocity twist -> linear wheel speeds

WHEEL_RADIUS = 1

# model power -> speed as linear with a deadzone near 0?


def get_wheel_speeds(V_WR_R: Twist2):
    return J_wheels @ V_WR_R.S