import asyncio
import logging
import random
from contextlib import nullcontext
from functools import partial
from typing import Any, ContextManager, Tuple

import aiohttp
import cv2
import h5pyd
import numpy as np
import pytest
from fastapi import FastAPI

from fastapi_h5.h5types import H5CalculatedDataset, H5SimpleShape
from fastapi_h5.utils import _canonical_to_h5, _path_to_uuid


@pytest.mark.asyncio
async def test_lambda(h5_app: FastAPI) -> None:
    def get_data() -> Tuple[dict[str, Any], ContextManager[Any]]:
        def get_42():
            return 42

        def full_image() -> np.array:
            return np.ones((1000, 1000))

        def never_run() -> None:
            raise Exception

        def scale_image(factor):
            img = full_image()
            new_size = (np.array(img.shape) / factor).astype(np.int64)
            img = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
            return img

        data = {
            "live": 34,
            "image": np.ones((1000, 1000)),
            "danger": never_run,
            "image_scaled": {str(i): partial(scale_image, i) for i in range(2, 10)},
            "double": get_42,
        }
        return data, nullcontext()  # type: ignore

    h5_app.state.get_data = get_data

    def work() -> None:
        f = h5pyd.File(
            "/", "r", endpoint="http://localhost:5000/results", timeout=1, retries=0
        )
        logging.info("live %s", f["live"][()])
        logging.info("keys %s", list(f.keys()))
        assert "danger" in f.keys()
        assert f["image_scaled/5"].shape == (200, 200)

    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, work)


@pytest.mark.asyncio
async def test_caching(h5_app: FastAPI) -> None:
    def get_data() -> Tuple[dict[str, Any], ContextManager[Any]]:
        def rand():
            return np.ones((100, 100)) * random.random()

        data = {"random": rand}
        return data, nullcontext()  # type: ignore

    h5_app.state.get_data = get_data

    def work() -> None:
        f = h5pyd.File(
            "/", "r", endpoint="http://localhost:5000/results", timeout=1, retries=0
        )
        assert f["random"].shape == (100, 100)
        full = f["random"][:]
        # fetching the full dataset at once is a single call to the function.
        assert np.array_equal(full, np.ones((100, 100)) * full[0, 0])

        first = f["random"][:50]
        second = f["random"][50:]
        # every value call, event to a slice calls the function again.
        assert not np.array_equal(first, second)

    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, work)


@pytest.mark.asyncio
async def test_fancy(h5_app: FastAPI) -> None:
    def get_data() -> Tuple[dict[str, Any], ContextManager[Any]]:
        def get_ds():
            arr = np.ones((10, 10))

            h5shape = H5SimpleShape(dims=list(arr.shape))

            canonical = arr.dtype.descr[0][1]
            h5type = _canonical_to_h5(canonical)

            return H5CalculatedDataset(
                shape=h5shape, type=h5type, get_value=lambda: arr
            )

        def bad():
            raise Exception("should never be called")

        def get_meta():
            h5shape = H5SimpleShape(dims=[12, 12])
            h5type = _canonical_to_h5("<f8")
            return H5CalculatedDataset(shape=h5shape, type=h5type, get_value=bad)

        data = {"fullds": get_ds, "onlymeta": get_meta}
        return data, nullcontext()  # type: ignore

    h5_app.state.get_data = get_data
    endpoint = "http://localhost:5000/results"
    metadata_id = _path_to_uuid(["onlymeta"], "d-", include_path=True)
    values_id = _path_to_uuid(["fullds"], "d-", include_path=True)
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{endpoint}/datasets/{metadata_id}") as response:
            response.raise_for_status()
            assert (await response.json())["shape"]["dims"] == [12, 12]

        async with session.get(f"{endpoint}/datasets/{values_id}/value") as response:
            response.raise_for_status()
            values = np.frombuffer(await response.read(), dtype=np.float64)
            np.testing.assert_array_equal(values, np.ones(100))

    def work() -> None:
        f = h5pyd.File("/", "r", endpoint=endpoint, timeout=1, retries=0)
        assert f["fullds"].shape == (10, 10)
        assert np.array_equal(f["fullds"], np.ones((10, 10)))

        assert f["onlymeta"].shape == (12, 12)
        assert f["onlymeta"].dtype == np.float64

    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, work)
