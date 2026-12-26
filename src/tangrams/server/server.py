from pathlib import Path

import threading
import asyncio

from fastapi import FastAPI
import uvicorn

from .dashboard_router import create_dashboard_router
from .robots_router import create_robots_router, RobotConnectionsManager

class Server:
    CLIENT_DIR = Path(__file__).resolve().parent.parent / "client"

    def __init__(self, host="0.0.0.0", port=8000):
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run)
        
        self._app = FastAPI()

        # serve static files
        self._app.frontend("/", directory=self.CLIENT_DIR)

        # handle user dashboard websocket connections
        self._dashboard_router = create_dashboard_router()
        self._app.include_router(self._dashboard_router, prefix='/dashboard', tags=["Dashboard"])

        # handle robot websocket connections
        self.robots = RobotConnectionsManager(self._loop)
        self._robots_router = create_robots_router(self.robots)
        self._app.include_router(self._robots_router, prefix='/robots', tags=["Robots"])

        self._server = uvicorn.Server(uvicorn.Config(self._app, host=host, port=port))

    def _run(self):
        asyncio.set_event_loop(self._loop)

        try:
            self._loop.run_until_complete(self._server.serve())
        finally:
            self._loop.close()

    def start(self):
        self._thread.start()

        while not self._server.started:
            self._thread.join(timeout=0.01)

            if not self._thread.is_alive():
                raise RuntimeError("Server failed to start. Check Uvicorn logs.")

    def stop(self):
        if self._thread.is_alive():
            self._loop.call_soon_threadsafe(self._request_shutdown)
            self._thread.join()

    def _request_shutdown(self):
        self._server.should_exit = True

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()