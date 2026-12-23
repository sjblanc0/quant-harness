"""A model that learns: a ridge regression on past returns, refitted every week."""

from dataclasses import dataclass

import numpy as np

from strata_harness import Model, daily, weekly

LAGS = (1, 5, 20)


@dataclass
class Ridge(Model):
    penalty: float = 10.0
    gross: float = 1.0

    when = daily(at="close+10m")
    refit = weekly(at="close+5m")
    window = "500D"

    def features(self, close):
        """symbol x lag, for every day: standardised trailing returns."""
        x = np.stack([close.pct_change(n).to_numpy() for n in LAGS], axis=-1)
        return x / (np.nanstd(x, axis=(0, 1)) + 1e-9)

    def fit(self, ctx):
        close = ctx.history("close")
        x = self.features(close)[:-1].reshape(-1, len(LAGS))
        y = close.pct_change().to_numpy()[1:].reshape(-1)
        known = np.isfinite(x).all(axis=1) & np.isfinite(y)
        x, y = x[known], y[known]
        return np.linalg.solve(x.T @ x + self.penalty * np.eye(len(LAGS)), x.T @ y)

    def decide(self, ctx):
        close = ctx.history("close")
        score = self.features(close)[-1] @ ctx.fitted
        score = np.nan_to_num(score - np.nanmean(score))
        size = np.abs(score).sum()
        return dict(zip(close.columns, self.gross * score / size, strict=True)) if size else {}
