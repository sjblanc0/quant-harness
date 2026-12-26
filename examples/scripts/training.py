"""Imported by reversal.strata, and run once when it is compiled. Prices are made up."""

import numpy as np
import strata

symbols = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"]
through = "2024-06-28"

noise = np.random.default_rng(1).normal(0, 0.02, size=(1000, len(symbols)))
returns = noise.copy()
returns[1:] -= 0.1 * noise[:-1]  # a tenth of each move is reversed the next day
close = np.cumprod(1 + returns, axis=0)

r1 = close[5:] / close[4:-1] - 1
r5 = close[5:] / close[:-5] - 1
features = np.column_stack([r1[:-1].ravel(), r5[:-1].ravel()])
target = r1[1:].ravel()  # the return of the next day
weights = np.linalg.lstsq(features, target, rcond=None)[0]
scorer = strata.linear(["r1", "r5"], weights)
