from pathlib import Path

import threading
import asyncio

import time

from fastapi import FastAPI
import uvicorn

import pygame

import numpy as np
from spatialmath import SE2, Twist2

from tangrams.dashboard import dashboard_router
from tangrams.robots import robots_router, robot_connections

from tangrams.wheel_controller import get_wheel_speeds

from tangrams.cv import ApriltagDetector

app = FastAPI()

# serve static files
app.frontend("/", directory=Path(__file__).resolve().parent / 'client')

# handle user dashboard websocket connections
app.include_router(dashboard_router, prefix='/dashboard', tags=["Dashboard"])

# handle robot websocket connections
app.include_router(robots_router, prefix='/robots', tags=["Robots"])

server_loop = asyncio.new_event_loop()

def run_server():
    asyncio.set_event_loop(server_loop)
    server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=8000))
    server_loop.run_until_complete(server.serve())

threading.Thread(target=run_server, daemon=True).start()

detector = ApriltagDetector(imshow_window="Camera")

T_WDest = SE2(12, 12, np.pi/2)
POWER = 0.3

pygame.init()
window = pygame.display.set_mode((100,100))

clock = pygame.time.Clock()
FPS = 20

done = False

while not done:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            done = True

    ## KEYBOARD CONTROL
        
    # keys = pygame.key.get_pressed()

    # t_move_R = np.zeros(2)

    # if keys[pygame.K_w]:
    #     t_move_R[0] += 1
    # if keys[pygame.K_s]:
    #     t_move_R[0] -= 1
    
    # if keys[pygame.K_d]:
    #     t_move_R[1] -= 1
    # if keys[pygame.K_a]:
    #     t_move_R[1] += 1

    # theta_move = 0
    # if keys[pygame.K_k]:
    #     theta_move -= 1
    # if keys[pygame.K_j]:
    #     theta_move += 1

    # ## CV CONTROL

    start_time = time.monotonic()

    T_WRs = detector.get_poses()

    T_WR = T_WRs.get("smalltriangle1")

    # print("Time CV:", time.monotonic() - start_time)

    if T_WR is None:
        direction = np.array((0, 0))
        rotation_dir = 0
    else:
        print("Position:", T_WR.t)
        t_RDest_W = T_WDest.t - T_WR.t

        if np.linalg.norm(t_RDest_W) < 3:
            t_move_W = np.array((0, 0))
        else:
            t_move_W /= np.linalg.norm(t_RDest_W)

        print("Direction Relative to the Ground:", t_move_W)
        t_move_R = T_WR.R @ t_move_W
        print("Direction Relative to the Robot:", t_move_R)

        # t_move_R[0] *= -1
        t_move_R[1] *= -1

        theta_RDest = T_WDest.theta() - T_WR.theta()

        if np.linalg.norm(theta_RDest) < 0.2:
            theta_move = 0
        else:
            theta_move /= np.linalg.norm(theta_RDest)

        # theta_move = 0

    ##

    v_WRo_R = t_move_R
    w_WR = theta_move * 0.1
    V_WR_R = Twist2(v_WRo_R, w_WR)

    wheel_speeds = get_wheel_speeds(V_WR_R)

    # ensure power never exceeds max of 1 for each wheel
    wheel_powers = wheel_speeds
    max_wheel_speed = np.max(np.abs(wheel_powers))
    if max_wheel_speed != 0:
        wheel_powers /= max_wheel_speed
    wheel_powers *= POWER

    # print("Wheel Powers", wheel_powers)

    # print("Time:", time.monotonic() - start_time)

    if 'smalltriangle1' in robot_connections:
        send_action = robot_connections['smalltriangle1'].send_action(wheel_powers.tolist())
        asyncio.run_coroutine_threadsafe(send_action, server_loop)
        

    pygame.display.flip()
    clock.tick(20)

pygame.quit()