"""Small models the tests deploy."""

from dataclasses import dataclass

import numpy as np

from strata_harness import Model, daily, intraday, weekly


@dataclass
class Tilt(Model):
    """Leans towards recent winners, scaled by something it refits every week."""

    n: int = 20
    when = daily(at="close+5m")
    refit = weekly(at="close+3m")
    window = "120D"

    def fit(self, ctx):
        assert ctx.account is None
        return float(ctx.history("close").pct_change().std().mean())

    def decide(self, ctx):
        ctx.state["calls"] = ctx.state.get("calls", 0) + 1
        close = ctx.history("close", self.n)
        score = np.tanh((close.iloc[-1] / close.iloc[0] - 1) / (ctx.fitted * 5))
        return score / len(score) * (0.5 if ctx.state["calls"] % 2 else 0.9)


class Fast(Model):
    when = intraday("5m", start="open+30m", end="close-10m")
    window = "5D"

    def decide(self, ctx):
        close = ctx.history("close", 12)["AAA"]
        return {"AAA": 0.8 if close.iloc[-1] > close.mean() else -0.8}


class Hold(Model):
    window = "30D"

    def decide(self, ctx):
        return {"AAA": 1.0}


class Broken(Model):
    window = "30D"

    def decide(self, ctx):
        raise RuntimeError("model bug")


class Greedy(Model):
    window = "30D"

    def decide(self, ctx):
        return {"AAA": 3.0}
