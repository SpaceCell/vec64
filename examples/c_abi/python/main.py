"""Uses a Vec64 from a Rust library as a NumPy array, without copying."""

import ctypes
import sys

import numpy as np


class Vec64(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_void_p), ("len", ctypes.c_size_t), ("cap", ctypes.c_size_t)]

    def array(self, dtype):
        """Returns the elements as an array, which is valid until the vector grows or is freed."""
        items = (ctypes.c_byte * (self.len * np.dtype(dtype).itemsize)).from_address(self.ptr)
        return np.frombuffer(items, dtype)


library = ctypes.CDLL(sys.argv[1])
library.prices_new.argtypes = [ctypes.c_size_t]
library.prices_new.restype = Vec64
library.prices_total.argtypes = [ctypes.POINTER(Vec64)]
library.prices_total.restype = ctypes.c_double
library.vec64_extend.argtypes = [
    ctypes.POINTER(Vec64), ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
]
library.vec64_extend.restype = ctypes.c_bool
library.vec64_free.argtypes = [ctypes.POINTER(Vec64), ctypes.c_size_t]
library.vec64_free.restype = None

prices = library.prices_new(4)

extra = np.array([250.0, 101.5, 98.0])
if not library.vec64_extend(ctypes.byref(prices), extra.ctypes.data, len(extra), extra.itemsize):
    raise MemoryError

values = prices.array(np.float64)
values[0] = 99.0

print(f"Python: {len(values)} prices, total {library.prices_total(ctypes.byref(prices)):g}")
del values
library.vec64_free(ctypes.byref(prices), extra.itemsize)
