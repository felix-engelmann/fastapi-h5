import asyncio
import logging
from contextlib import nullcontext
from typing import Any, ContextManager, Tuple

import aiohttp
import h5pyd
import numpy as np
import pytest
from fastapi import FastAPI
from readerwriterlock.rwlock import RWLockFair

from fastapi_h5.utils import _path_to_uuid, _uuid_to_obj


@pytest.mark.asyncio
async def test_mapping(h5_app: FastAPI) -> None:
    def get_data() -> Tuple[dict[str, Any], ContextManager[None]]:
        data = {
            "map": {
                "x": [
                    np.float64(-14.96431272),
                    np.float64(-14.76401095),
                    np.float64(-14.56276384),
                    np.float64(-14.361908),
                    np.float64(-14.16112703),
                ],
                "y": [
                    np.float64(-10.00637736),
                    np.float64(-10.00502708),
                    np.float64(-10.00403313),
                    np.float64(-10.00349819),
                    np.float64(-10.00320074),
                ],
                "values": [
                    np.float32(0.6831444),
                    np.float32(0.0),
                    np.float32(0.039953336),
                    np.float32(0.14946304),
                    np.float32(0.0),
                ],
            },
            "control": {},
            "azint": {"data": []},
        }
        return data, nullcontext()

    h5_app.state.get_data = get_data

    async with aiohttp.ClientSession() as session:
        st = await session.get("http://localhost:5000/results")
        data = await st.json()
        logging.info("content %s", data)

    def work() -> None:
        f = h5pyd.File("/", "r", endpoint="http://localhost:5000/results")
        logging.info("file %s", list(f.keys()))
        logging.info("typ %s", f["map"])
        logging.info("comp %s", f["map/values"])
        logging.info("comp data %s", f["map/values"][:])
        assert f["map/values"].dtype == np.float32
        assert f["map/x"].dtype == np.float64

    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, work)


@pytest.mark.asyncio
async def test_lock(h5_app: FastAPI) -> None:
    rw_lock = RWLockFair()
    r_lock = rw_lock.gen_rlock()
    w_lock = rw_lock.gen_wlock()

    def get_data() -> Tuple[dict[str, Any], ContextManager[Any]]:
        dt = np.dtype({"names": ["a", "b"], "formats": [float, int]})
        arr = np.array([(0.5, 1)], dtype=dt)
        data = {
            "live": 34,
            "other": {"third": [1, 2, 3]},  # only _attrs allowed in root
            "other_attrs": {"NX_class": "NXother"},
            "spaced group": {"space ds": 4, "space ds_attrs": {"bla": 5}},
            "spaced group_attrs": {"spaced attr": 3},
            "image": np.ones((1000, 1000)),
            "specialtyp": np.ones((10, 10), dtype=">u8"),
            "specialtyp_attrs": {"NXdata": "NXspecial"},
            "composite": arr,
            "composite_attrs": {"axes": ["I", "q"]},
            "hello": "World",
            "_attrs": {"NX_class": "NXentry"},
        }
        return data, rw_lock.gen_rlock()  # type: ignore

    h5_app.state.get_data = get_data

    endpoint = "http://localhost:5000/results"

    def dataset_url(path: str) -> str:
        return f"{endpoint}/datasets/{_path_to_uuid(path.split('/'), 'd-')}"

    targets = {
        path: dataset_url(path)
        for path in ("live", "spaced group/space ds", "image", "specialtyp", "hello")
    }
    for group in ("other", "spaced group"):
        targets[group] = f"{endpoint}/groups/{_path_to_uuid([group], 'g-')}"
    targets["composite values"] = f"{dataset_url('composite')}/value"

    blocked_timeout = aiohttp.ClientTimeout(total=0.5)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as session:
        with w_lock:
            for name, url in targets.items():
                with pytest.raises(asyncio.TimeoutError):
                    async with session.get(url, timeout=blocked_timeout) as response:
                        pytest.fail(
                            f"{name} returned HTTP {response.status} with a write lock held"
                        )

        for url in targets.values():
            async with session.get(url) as response:
                response.raise_for_status()

    def work_read_lock() -> None:
        with r_lock, h5pyd.File("/", "r", endpoint=endpoint) as f:
            logging.info("file %s", f["live"][()])
            logging.info("typ %s", f["specialtyp"])
            logging.info("comp %s", f["composite"])
            logging.info("comp data %s", f["composite"][:])
            logging.info("spaces %s", list(f["spaced group"].keys()))
            assert list(f["spaced group"].keys()) == ["space ds"]
            assert f["spaced group"].attrs["spaced attr"] == 3
            assert f["spaced group/space ds"][()] == 4
            assert f["spaced group/space ds"].attrs["bla"] == 5
            assert f["specialtyp"].dtype == ">u8"
            assert f["specialtyp"].attrs["NXdata"] == "NXspecial"
            assert f["other"].attrs["NX_class"] == "NXother"
            assert f.attrs["NX_class"] == "NXentry"
            assert list(f["composite"].attrs["axes"]) == ["I", "q"]
            assert f["composite"].dtype == np.dtype(
                {"names": ["a", "b"], "formats": [float, int]}
            )
            assert np.array_equal(f["image"], np.ones((1000, 1000)))

    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, work_read_lock)


@pytest.mark.asyncio
async def test_root(h5_app: FastAPI) -> None:
    def get_data() -> Tuple[dict[str, Any], ContextManager[None]]:
        dt = np.dtype({"names": ["a", "b"], "formats": [float, int]})

        arr = np.array([(0.5, 1)], dtype=dt)

        data = {
            "live": 34,
            "other": {"third": [1, 2, 3]},  # only _attrs allowed in root
            "other_attrs": {"NX_class": "NXother"},
            "spaced group": {"space ds": 4, "space ds_attrs": {"bla": 5}},
            "spaced group_attrs": {"spaced attr": 3},
            "image": np.ones((1000, 1000)),
            "specialtyp": np.ones((10, 10), dtype=">u8"),
            "specialtyp_attrs": {"NXdata": "NXspecial"},
            "composite": arr,
            "composite_attrs": {"axes": ["I", "q"]},
            "hello": "World",
            "_attrs": {"NX_class": "NXentry"},
        }
        return data, nullcontext()

    h5_app.state.get_data = get_data
    image_id = _path_to_uuid(["image"], "d-")
    image_url = f"http://localhost:5000/results/datasets/{image_id}/value"

    async with aiohttp.ClientSession() as session:
        st = await session.get("http://localhost:5000/results")
        data = await st.json()
        logging.info("content %s", data)

        comr_data = await session.get(image_url, headers={"Accept-Encoding": "gzip"})
        comr_data.raise_for_status()
        data_len = comr_data.content_length
        logging.info("data len %d", data_len)
        logging.info("headers are %s", comr_data.headers.items())
        assert comr_data.headers["Content-Encoding"] == "gzip"
        assert data_len == 11683

    async with aiohttp.ClientSession() as session:
        comr_data = await session.get(
            image_url,
            headers={"Accept-Encoding": "deflate"},
        )
        comr_data.raise_for_status()
        data_len = comr_data.content_length
        logging.info("data len %d", data_len)
        logging.info("headers are %s", comr_data.headers.items())
        assert "Content-Encoding" not in comr_data.headers
        assert data_len == 8e6

    def work() -> None:
        f = h5pyd.File("/", "r", endpoint="http://localhost:5000/results")
        logging.info("file %s", f["live"][()])
        logging.info("typ %s", f["specialtyp"])
        logging.info("comp %s", f["composite"])
        logging.info("comp data %s", f["composite"][:])
        logging.info("spaces %s", list(f["spaced group"].keys()))
        assert list(f["spaced group"].keys()) == ["space ds"]
        assert f["spaced group"].attrs["spaced attr"] == 3
        assert f["spaced group/space ds"][()] == 4
        assert f["spaced group/space ds"].attrs["bla"] == 5
        assert f["specialtyp"].dtype == ">u8"
        assert f["specialtyp"].attrs["NXdata"] == "NXspecial"
        assert f["other"].attrs["NX_class"] == "NXother"
        assert f.attrs["NX_class"] == "NXentry"
        assert list(f["composite"].attrs["axes"]) == ["I", "q"]
        assert f["composite"].dtype == np.dtype(
            {"names": ["a", "b"], "formats": [float, int]}
        )
        assert np.array_equal(f["image"], np.ones((1000, 1000)))

    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, work)


@pytest.mark.asyncio
async def test_slice(h5_app: FastAPI) -> None:
    def get_data() -> Tuple[dict[str, Any], ContextManager[None]]:
        return {
            "image": [[r * 100 + c for c in range(10)] for r in range(10)],
        }, nullcontext()

    h5_app.state.get_data = get_data
    image_id = _path_to_uuid(["image"], "d-", include_path=True)

    async with aiohttp.ClientSession() as session:
        comr_data = await session.get(
            f"http://localhost:5000/results/datasets/{image_id}/value",
            params={"select": "[2:5,7:20]"},
            headers={"Accept-Encoding": "deflate"},
        )
        comr_data.raise_for_status()
        orig = np.array([[r * 100 + c for c in range(10)] for r in range(10)])
        logging.info("original %s", orig.dtype)
        raw = await comr_data.content.read()
        arr = np.frombuffer(raw, dtype=np.int64)
        assert np.array_equal(orig[2:5, 7:20].reshape(-1), arr)
        logging.info("got data %s", arr)


def test_encoded_object_id_resolves_without_scanning() -> None:
    class NoScanDict(dict):
        def items(self):
            pytest.fail("An encoded object ID should resolve without scanning")

    path = ["spaced group", "mått"]
    object_id = _path_to_uuid(path, "d-", include_path=True)
    data = NoScanDict({"spaced group": {"mått": 42}, "other": 99})
    assert _uuid_to_obj(data, object_id) == (42, path)

    data["spaced group"]["mått"] = 43
    assert _uuid_to_obj(data, object_id) == (43, path)

    other_id = _path_to_uuid(["other"], "d-", include_path=True)
    other_path = other_id.partition("~")[2]
    with pytest.raises(KeyError):
        _uuid_to_obj(data, f"{object_id.partition('~')[0]}~{other_path}")


def test_long_path_can_be_included_in_url() -> None:
    name = "x" * 200
    object_id = _path_to_uuid([name], "d-", include_path=True)
    assert len(object_id) > 255
    assert _uuid_to_obj({name: 42}, object_id) == (42, [name])


def test_dtype_to_h5() -> None:
    numpytypes = {
        "u1",
        ">u2",
        ">u4",
        ">u8",
        "u1",
        "<u2",
        "<u4",
        "<u8",
        "i1",
        ">i2",
        ">i4",
        ">i8",
        "<i2",
        "<i4",
        "<i8",
        # ">f2",
        ">f4",
        ">f8",
        # ">f16",
        # "<f2",
        "<f4",
        "<f8",
        # "<f16"
    }
    for typ in numpytypes:
        dtype = np.dtype(typ)
        # {"base": "H5T_IEEE_F64LE", "class": "H5T_FLOAT"}
        # {"base": "H5T_STD_I64LE", "class": "H5T_INTEGER"}
        canonical = dtype.descr[0][1]
        if canonical.startswith(">"):
            order = "BE"
        else:
            order = "LE"
        bytelen = int(canonical[2:])
        if canonical[1] == "f":
            # floating
            htyp = {"class": "H5T_FLOAT"}
            htyp["base"] = f"H5T_IEEE_F{8 * bytelen}{order}"
        elif canonical[1] in ["u", "i"]:
            htyp = {"class": "H5T_INTEGER"}
            signed = canonical[1].upper()
            htyp["base"] = f"H5T_STD_{signed}{8 * bytelen}{order}"
        else:
            raise NotImplementedError()
        logging.info("%s %s", typ, htyp)
        logging.info("%s %s, %s", typ, dtype, canonical)
