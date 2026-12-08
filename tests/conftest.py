import asyncio
from collections.abc import AsyncIterator

import pytest_asyncio
import uvicorn
from fastapi import FastAPI

from fastapi_h5 import router


@pytest_asyncio.fixture
async def h5_app() -> AsyncIterator[FastAPI]:
    app = FastAPI()
    app.include_router(router, prefix="/results")
    server = uvicorn.Server(uvicorn.Config(app, port=5000, log_level="debug"))
    server_task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            if server_task.done():
                await server_task
                raise RuntimeError("The test server exited before starting")
            await asyncio.sleep(0.01)
        yield app
    finally:
        server.should_exit = True
        await server_task
