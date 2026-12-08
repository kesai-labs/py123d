"""Returning the freed heap memory of the process to the operating system."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from typing import Any, Optional


@lru_cache(maxsize=1)
def _malloc_trim() -> Optional[Any]:
    """glibc's ``malloc_trim``, None where it is not available (other C libraries, other systems).

    The symbol is looked up in the libraries the process has loaded already (``dlopen(NULL)``): no search for the C
    library, which on Linux starts an ``ldconfig`` process.
    """
    try:
        trim = ctypes.CDLL(None).malloc_trim
    except (OSError, AttributeError):
        return None
    trim.argtypes = [ctypes.c_size_t]
    trim.restype = ctypes.c_int
    return trim


def release_freed_memory() -> bool:
    """Returns the freed heap memory of the process to the operating system.

    glibc keeps the memory that a closed video encoder freed: a process that encodes one video after another (one
    log after another, e.g. ZOD's one log per frame) grew by about 2 GB per closed SVT-AV1 encoder of 3848x2168
    images (PyAV 15.1, SVT-AV1 3.0), with ``malloc_trim`` by 0.2 GB.

    ``malloc_trim`` walks every heap of the process while holding its locks, so other threads that allocate wait for
    it. Call it once after a batch of work (e.g. a log), not after each encoder.

    :return: True if memory was returned, False if none was or ``malloc_trim`` is not available (no glibc).
    """
    trim = _malloc_trim()
    return trim is not None and bool(trim(0))
