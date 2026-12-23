"""Day trading: follow a short trend every five minutes, and be flat by the close."""

from dataclasses import dataclass

import pandas as pd

from strata_harness import Model, intraday


@dataclass
class IntradayTrend(Model):
    fast: int = 6
    slow: int = 36

    when = intraday("5m", start="open+30m", end="close-10m")
    window = "5D"

    def decide(self, ctx):
        close = ctx.history("close", self.slow)
        if ctx.now >= ctx.closes_at - pd.Timedelta("10m"):
            return {}
        up = close.iloc[-self.fast :].mean() > close.mean()
        return up / len(up)
