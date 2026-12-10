import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import fsspec
import numpy as np
import numpy.typing as npt
import omfiles
import pytest
import xarray as xr
from fsspec.implementations.cached import CachingFileSystem
from fsspec.implementations.local import LocalFileSystem
from fsspec.implementations.memory import MemoryFileSystem
from s3fs import S3FileSystem

from .test_utils import filter_numpy_size_warning

# --- Fixtures ---


@pytest.fixture
def memory_fs():
    return MemoryFileSystem()


@pytest.fixture
def local_fs():
    return LocalFileSystem()


@pytest.fixture
def s3_test_file():
    return "test-bucket/temperature.om"


@pytest.fixture
def s3_test_data():
    return create_test_data(shape=(6, 8, 120))


@pytest.fixture
def s3_options(tmp_path, s3_test_file, s3_test_data):
    path = tmp_path / "temperature.om"
    writer = omfiles.OmFileWriter(str(path))
    variable = writer.write_array(s3_test_data, chunks=[2, 2, 30], name="temperature", compression="fpx_xor_2d")
    writer.close(variable)
    payload = path.read_bytes()

    class ObjectHandler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.serve_object()

        def do_GET(self):
            self.serve_object()

        def serve_object(self):
            if self.path != f"/{s3_test_file}":
                self.send_error(404)
                return

            byte_range = self.headers.get("Range")
            if byte_range is None:
                self.send_response(200)
                body = payload
            else:
                start, end = map(int, byte_range.removeprefix("bytes=").split("-"))
                end = min(end, len(payload) - 1)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                body = payload[start : end + 1]

            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), ObjectHandler) as server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            yield {
                "anon": True,
                "endpoint_url": f"http://127.0.0.1:{server.server_port}",
                "default_block_size": 4096,
                "default_cache_type": "none",
            }
        finally:
            server.shutdown()
            worker.join()


@pytest.fixture
def s3_backend(s3_options):
    return S3FileSystem(**s3_options)


@pytest.fixture
def s3_backend_with_cache(s3_backend, tmp_path):
    return CachingFileSystem(fs=s3_backend, cache_storage=str(tmp_path / "cache"))


@pytest.fixture
async def s3_backend_async(s3_options):
    return S3FileSystem(**s3_options, asynchronous=True)


# --- Helpers ---


def create_test_data(shape=(10, 10), dtype: npt.DTypeLike = np.float32) -> np.ndarray:
    return np.arange(np.prod(shape)).reshape(shape).astype(dtype)


def write_simple_omfile(writer, data, name="test_data"):
    metadata = writer.write_scalar("Test data", name="description")
    variable = writer.write_array(
        data, chunks=[max(1, data.shape[0] // 2), max(1, data.shape[1] // 2)], name=name, children=[metadata]
    )
    writer.close(variable)


def assert_file_exists(fs, path):
    assert fs.exists(path)
    assert fs.size(path) > 0


# --- Tests ---


def test_local_read(local_fs, temp_om_file):
    reader = omfiles.OmFileReader.from_fsspec(local_fs, temp_om_file)
    data = reader[0:5, 0:5]
    np.testing.assert_array_equal(data, np.arange(25).reshape(5, 5))


def test_s3_read(s3_backend, s3_test_file, s3_test_data):
    reader = omfiles.OmFileReader.from_fsspec(s3_backend, s3_test_file)
    data = reader[2:4, 3:6, 0:100]
    assert data.shape == (2, 3, 100)
    assert data.dtype == np.float32
    assert np.isfinite(data).all()
    np.testing.assert_array_equal(data, s3_test_data[2:4, 3:6, 0:100])


def test_s3_read_with_cache(s3_backend_with_cache, s3_test_file, s3_test_data):
    reader = omfiles.OmFileReader.from_fsspec(s3_backend_with_cache, s3_test_file)
    data = reader[2:4, 3:6, 0:100]
    assert data.shape == (2, 3, 100)
    assert data.dtype == np.float32
    assert np.isfinite(data).all()
    np.testing.assert_array_equal(data, s3_test_data[2:4, 3:6, 0:100])


@pytest.mark.asyncio
async def test_s3_read_async(s3_backend_async, s3_test_file, s3_test_data):
    reader = await omfiles.OmFileReaderAsync.from_fsspec(s3_backend_async, s3_test_file)
    data = await reader.read_array((slice(2, 4), slice(3, 6), slice(0, 100)))
    assert data.shape == (2, 3, 100)
    assert data.dtype == np.float32
    assert np.isfinite(data).all()
    np.testing.assert_array_equal(data, s3_test_data[2:4, 3:6, 0:100])


@filter_numpy_size_warning
def test_s3_xarray(s3_options, s3_test_file, s3_test_data, tmp_path):
    backend = fsspec.open(
        f"blockcache::s3://{s3_test_file}",
        mode="rb",
        s3=s3_options,
        blockcache={"cache_storage": str(tmp_path / "cache")},
    )
    selection = (slice(2, 4), slice(3, 6), slice(0, 100))
    with xr.open_dataset(backend, engine="om") as ds:
        np.testing.assert_array_equal(ds["temperature"][selection].values, s3_test_data[selection])


def test_fsspec_reader_close(local_fs, temp_om_file):
    with local_fs.open(temp_om_file, "rb") as f:
        reader = omfiles.OmFileReader(f)
        assert reader.shape == (5, 5)
        assert reader.chunks == (5, 5)
        assert not reader.closed
        data = reader[0:4, 0:4]
        assert data.dtype == np.float32
        assert data.shape == (4, 4)
        reader.close()
        assert reader.closed
        with pytest.raises(ValueError):
            _ = reader[0:4, 0:4]
    with local_fs.open(temp_om_file, "rb") as f:
        with omfiles.OmFileReader(f) as reader:
            ctx_data = reader[0:4, 0:4]
            np.testing.assert_array_equal(ctx_data, data)
        assert reader.closed

    # Data obtained before closing should still be valid
    expected = [
        [0.0, 1.0, 2.0, 3.0],
        [5.0, 6.0, 7.0, 8.0],
        [10.0, 11.0, 12.0, 13.0],
        [15.0, 16.0, 17.0, 18.0],
    ]
    np.testing.assert_array_equal(data, expected)


def test_fsspec_file_actually_closes(local_fs, temp_om_file):
    reader = omfiles.OmFileReader.from_fsspec(local_fs, temp_om_file)
    assert reader.shape == (5, 5)
    assert reader.chunks == (5, 5)
    assert reader.dtype == np.float32
    reader.close()
    assert reader.closed
    with pytest.raises((ValueError, OSError)):
        reader[0:5]


def test_write_memory_fsspec(memory_fs):
    data = create_test_data()
    writer = omfiles.OmFileWriter.from_fsspec(memory_fs, "test_memory.om")
    write_simple_omfile(writer, data)
    assert_file_exists(memory_fs, "test_memory.om")


def test_write_local_fsspec(local_fs):
    data = create_test_data(shape=(20, 15), dtype=np.float64)
    with tempfile.NamedTemporaryFile(suffix=".om", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        writer = omfiles.OmFileWriter.from_fsspec(local_fs, tmp_path)
        write_simple_omfile(writer, data, name="local_test_data")
        assert os.path.exists(tmp_path)
        assert os.path.getsize(tmp_path) > 0

        reader = omfiles.OmFileReader.from_fsspec(local_fs, tmp_path)
        np.testing.assert_array_equal(reader[:], data)

    finally:
        os.unlink(tmp_path)


def test_write_hierarchical_fsspec(memory_fs):
    temperature = create_test_data(shape=(5, 5, 10))
    humidity = create_test_data(shape=(5, 5, 10))
    writer = omfiles.OmFileWriter.from_fsspec(memory_fs, "hierarchical_test.om")
    temp_var = writer.write_array(temperature, chunks=[5, 5, 5], name="temperature", scale_factor=100.0)
    humid_var = writer.write_array(humidity, chunks=[5, 5, 5], name="humidity", scale_factor=100.0)
    temp_units = writer.write_scalar("celsius", name="units")
    temp_desc = writer.write_scalar("Surface temperature", name="description")
    temp_dims = writer.write_scalar("lat,lon,time", name="_ARRAY_DIMENSIONS")
    humid_units = writer.write_scalar("percent", name="units")
    humid_desc = writer.write_scalar("Relative humidity", name="description")
    humid_dims = writer.write_scalar("lat,lon,time", name="_ARRAY_DIMENSIONS")
    temp_metadata = writer.write_group("temp_metadata", [temp_units, temp_desc, temp_dims])
    humid_metadata = writer.write_group("humid_metadata", [humid_units, humid_desc, humid_dims])
    root_group = writer.write_group("weather_data", [temp_var, humid_var, temp_metadata, humid_metadata])
    writer.close(root_group)
    assert_file_exists(memory_fs, "hierarchical_test.om")


def test_fsspec_roundtrip(memory_fs):
    # Write
    data = create_test_data(shape=(8, 8), dtype=np.float32)
    writer = omfiles.OmFileWriter.from_fsspec(memory_fs, "roundtrip.om")
    # fpx_xor_2d is a lossless compression
    variable = writer.write_array(data, chunks=[4, 4], name="roundtrip_data", compression="fpx_xor_2d")
    writer.close(variable)
    assert_file_exists(memory_fs, "roundtrip.om")
    # Read
    reader = omfiles.OmFileReader.from_fsspec(memory_fs, "roundtrip.om")
    read_data = reader[:]
    np.testing.assert_array_equal(data, read_data)
    reader.close()


def test_fsspec_multithreaded_read(memory_fs):
    """Test that it is safe to release the GIL when using a Py<PyAny> (fsspec) as a storage backend."""
    num_threads = 16
    slice_size = 10
    data = np.arange(num_threads * slice_size * 10).reshape(num_threads * slice_size, 10).astype(np.float32)
    writer = omfiles.OmFileWriter.from_fsspec(memory_fs, "threaded_test.om")
    root_var = writer.write_array(data, chunks=[5, 5], name="test")
    writer.close(root_var)

    # Read in multiple threads
    reader = omfiles.OmFileReader.from_fsspec(memory_fs, "threaded_test.om")
    starts = [i * slice_size for i in range(num_threads)]
    results = [None] * num_threads

    def read_slice(idx, start):
        arr = reader[start : start + slice_size, :]
        results[idx] = arr

    threads = [threading.Thread(target=read_slice, args=(idx, start)) for idx, start in enumerate(starts)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == num_threads
    for i, arr in enumerate(results):
        np.testing.assert_array_equal(arr, data[i * slice_size : (i + 1) * slice_size, :])
