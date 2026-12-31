import gc
import unittest

import numpy as np

from prices import Prices


class PricesTest(unittest.TestCase):
    def test_array_uses_the_same_memory(self):
        prices = Prices(3)
        values = prices.array()
        values[0] = 9.0
        self.assertEqual(prices.total(), 210.5)
        self.assertEqual(values.ctypes.data % 64, 0)

    def test_array_keeps_the_memory_allocated(self):
        part = Prices(100_000).array()[1:4]
        gc.collect()
        others = [Prices(100_000) for _ in range(4)]
        np.testing.assert_array_equal(part, [100.5, 101.0, 101.5])
        del others

    def test_growth_is_refused_while_an_array_is_in_use(self):
        prices = Prices(3)
        part = prices.array()[:1]
        with self.assertRaises(BufferError):
            prices.extend([1.0])
        del part
        gc.collect()
        prices.extend([1.0, 2.0])
        self.assertEqual(prices.array().tolist(), [100.0, 100.5, 101.0, 1.0, 2.0])

    def test_empty(self):
        prices = Prices(0)
        prices.extend([])
        self.assertEqual((len(prices), prices.array().size), (0, 0))
        self.assertRaises(ValueError, Prices, -1)


if __name__ == "__main__":
    unittest.main()
