import asyncio
from fastapi import WebSocket, APIRouter, WebSocketDisconnect

import time

ROBOT_IDS = { 
    'smalltriangle1', 'smalltriangle2',
    'mediumtriangle',
    'largetriangle1', 'largetriangle2',
    'square',
    'parallelogram'
}

class RobotConnectionsManager:

    def __init__(self, server_loop):
        self._server_loop = server_loop
        self._websockets = {}

    ## Server Thread Only

    async def _register(self, robot_id, ws):
        if robot_id not in ROBOT_IDS: 
            raise ValueError(f"INVALID ROBOT ID '{robot_id}'")
        
        # Send 0 action to sync the robot's clock with the server
        await ws.send_json(create_action([0, 0, 0]))

        if robot_id in self._websockets:
            raise ValueError(f"ROBOT '{robot_id}' ALREADY CONNECTED")

        self._websockets[robot_id] = ws
        
    def _unregister(self, robot_id, ws):
        if self._websockets.get(robot_id) is not ws: return
        del self._websockets[robot_id]

    async def _send_action(self, robot_id, action):
        ws = self._websockets.get(robot_id)

        if ws is None:
            return
        
        await ws.send_json(action)

    ## Main Thread Interface

    def is_connected(self, robot_id) -> bool:
        return robot_id in self._websockets
    
    def send_action(self, robot_id, wheel_powers):
        action = create_action(wheel_powers.tolist())

        return asyncio.run_coroutine_threadsafe(
            self._send_action(robot_id, action),
            self._server_loop,
        )

def create_action(wheel_powers):
    return {
        'timestamp_ns': time.monotonic_ns(),
        'wheel_powers': wheel_powers
    }

def create_robots_router(robot_connections_manager: RobotConnectionsManager):
    router = APIRouter()

    @router.websocket("/ws/{robot_id}")
    async def websocket_endpoint(ws: WebSocket, robot_id: str):
        await ws.accept()

        print(f"ROBOT '{robot_id}' CONNECTING...")

        try:
            await robot_connections_manager._register(robot_id, ws)

        except WebSocketDisconnect as e:
            print(f"ROBOT '{robot_id}' CONNECTING FAILED:", e)
            return
        
        except ValueError as e:
            print(f"ROBOT '{robot_id}' CONNECTING FAILED:", e)
            await ws.close(code=1008) # code: Policy Violation
            return

        print(f"ROBOT '{robot_id}' CONNECTED")

        try:
            # keep connection alive until disconnection
            async for msg in ws.iter_bytes():
                pass
  
        finally:
            print(f"ROBOT '{robot_id}' DISCONNECTED")
            robot_connections_manager._unregister(robot_id, ws)

    return router