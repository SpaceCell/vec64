"""Shares prices between NumPy and a Rust library."""

from prices import Prices

prices = Prices(4)
prices.extend([250.0, 101.5, 98.0])

values = prices.array()
values[0] = 99.0

print(f"Python: {len(prices)} prices, total {prices.total():g}")
