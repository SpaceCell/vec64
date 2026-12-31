"""Prices in memory allocated by a Rust library, available as NumPy arrays."""

import ctypes
import os
import weakref

import numpy as np


class _Vec64(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_void_p), ("len", ctypes.c_size_t), ("cap", ctypes.c_size_t)]


_SIZE = ctypes.sizeof(ctypes.c_double)
_library = ctypes.CDLL(os.environ["PRICES_LIBRARY"])
_library.prices_new.argtypes = [ctypes.c_size_t]
_library.prices_new.restype = _Vec64
_library.prices_total.argtypes = [ctypes.POINTER(_Vec64)]
_library.prices_total.restype = ctypes.c_double
_library.vec64_extend.argtypes = [
    ctypes.POINTER(_Vec64),
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
]
_library.vec64_extend.restype = ctypes.c_bool
_library.vec64_free.argtypes = [ctypes.POINTER(_Vec64), ctypes.c_size_t]
_library.vec64_free.restype = None


class Prices:
    """List of prices. Rust frees the memory once the list and its arrays are unused."""

    def __init__(self, count):
        if count < 0:
            raise ValueError("count must not be negative")
        self._vec = _library.prices_new(count)
        self._view = lambda: None

    def __del__(self):
        if hasattr(self, "_vec"):
            _library.vec64_free(self._vec, _SIZE)

    def __len__(self):
        return self._vec.len

    def array(self):
        """Returns the prices as an array, without copying."""
        view = self._view()
        if view is None:
            view = (ctypes.c_double * len(self)).from_address(self._vec.ptr)
            # Arrays refer to the view, which keeps the list and its memory alive.
            view.owner = self
            self._view = weakref.ref(view)
        return np.ctypeslib.as_array(view)

    def extend(self, prices):
        """Adds prices to the end. Raises BufferError while an array is in use."""
        if self._view() is not None:
            raise BufferError("cannot add prices while an array is in use")
        values = np.ascontiguousarray(prices, dtype=np.float64).ravel()
        if not _library.vec64_extend(self._vec, values.ctypes.data, values.size, _SIZE):
            raise MemoryError

    def total(self):
        """Returns the sum of the prices, calculated in Rust."""
        return _library.prices_total(self._vec)
