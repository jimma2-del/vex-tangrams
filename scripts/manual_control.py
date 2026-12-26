import pygame

import numpy as np
from spatialmath import Twist2

from tangrams.server import Server

from tangrams.wheel_controller import velocity_to_wheel_powers

CONTROL_HZ = 20
ROBOT_ID = 'smalltriangle1'

def main():
    pygame.init()
    window = pygame.display.set_mode((100,100))
    clock = pygame.time.Clock()

    with Server() as server:
        done = False

        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    done = True
                
            keys = pygame.key.get_pressed()

            t_move_R = np.zeros(2)

            if keys[pygame.K_w]:
                t_move_R[0] += 1
            if keys[pygame.K_s]:
                t_move_R[0] -= 1
            
            if keys[pygame.K_d]:
                t_move_R[1] -= 1
            if keys[pygame.K_a]:
                t_move_R[1] += 1

            theta_move = 0
            if keys[pygame.K_k]:
                theta_move -= 1
            if keys[pygame.K_j]:
                theta_move += 1

            v_WRo_R = t_move_R
            w_WR = theta_move * 0.1
            V_WR_R = Twist2(v_WRo_R, w_WR)

            wheel_powers = velocity_to_wheel_powers(V_WR_R)
            server.robots.send_action(ROBOT_ID, wheel_powers)
                
            pygame.display.flip()
            clock.tick(CONTROL_HZ)

    pygame.quit()

if __name__ == "__main__":
    main()