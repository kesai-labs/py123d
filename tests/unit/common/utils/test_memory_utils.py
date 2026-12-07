import ctypes
import platform
import sys

import pytest

from py123d.common.utils import memory_utils
from py123d.common.utils.memory_utils import _malloc_trim, release_freed_memory

_GLIBC = sys.platform.startswith("linux") and platform.libc_ver()[0] == "glibc"


@pytest.mark.skipif(not _GLIBC, reason="malloc_trim is a glibc function")
def test_malloc_trim_is_found_with_glibc():
    """Without it the memory of closed encoders is never returned, while everything else still works."""
    trim = _malloc_trim()
    assert trim is not None
    assert trim.argtypes == [ctypes.c_size_t] and trim.restype is ctypes.c_int


@pytest.mark.skipif(not _GLIBC, reason="malloc_trim is a glibc function")
def test_freed_memory_is_returned_with_glibc():
    """About 100 MB freed in small blocks (heap memory, below the mmap threshold) is given back."""
    blocks = [bytearray(1024) for _ in range(100_000)]
    del blocks
    assert release_freed_memory() is True


@pytest.mark.skipif(_GLIBC, reason="other C libraries and systems have no malloc_trim")
def test_release_does_nothing_without_glibc():
    assert _malloc_trim() is None
    assert release_freed_memory() is False


def test_release_without_malloc_trim(monkeypatch):
    monkeypatch.setattr(memory_utils, "_malloc_trim", lambda: None)
    assert release_freed_memory() is False


def test_release_passes_zero_padding_and_reports_the_result(monkeypatch):
    calls = []

    def trim(pad):
        calls.append(pad)
        return 1

    monkeypatch.setattr(memory_utils, "_malloc_trim", lambda: trim)
    assert release_freed_memory() is True
    assert calls == [0]
