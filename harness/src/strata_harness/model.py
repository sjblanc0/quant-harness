"""The one class you write."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import pandas as pd

from .broker import Account
from .data import Bars
from .schedule import Schedule, daily

Targets = Mapping[str, float] | pd.Series | None


class NoNewModel(Exception):
    """Raise it in ``fit`` to stay with the current model. That is no failure."""


@dataclass
class Context:
    """Everything a model may know at one scheduled moment, and nothing later."""

    now: pd.Timestamp
    symbols: list[str]
    fitted: Any = None  # the model in charge: what fit() returned, after load(). None at first
    account: Account | None = None  # None while fitting: a fit must not depend on positions
    state: dict[str, Any] = field(default_factory=dict)  # JSON-able memory between decisions
    closes_at: pd.Timestamp | None = None  # end of the current or latest session
    note: str = ""  # decide() may say something for the log
    recording: Any = None  # what decide() saw, if it can be replayed
    _bars: Bars | None = None
    _tables: Mapping[str, pd.DataFrame] = field(default_factory=dict)

    def history(self, field: str = "close", n: int | None = None) -> pd.DataFrame:
        """The last ``n`` completed bars of open/high/low/close/volume: time by symbol."""
        frame = getattr(self._bars, field)
        return frame if n is None else frame.iloc[-n:]

    def table(self, name: str) -> pd.DataFrame:
        """Rows of an extra dataset whose index (when each row became known) is not after now."""
        frame = self._tables[name]
        return frame.iloc[: frame.index.searchsorted(self.now, side="right")]

    @property
    def weights(self) -> pd.Series:
        """Current holdings as a fraction of equity."""
        return self.account.weights(self.history("close").ffill().iloc[-1])


class Model:
    """Subclass this. Only ``decide`` is required.

    Class attributes say when the model runs; constructor arguments are its parameters and
    come from the ``[params]`` table of the deployment.
    """

    when: ClassVar[Schedule] = daily(at="close+5m")  # when decide() runs
    refit: ClassVar[Schedule | None] = None  # when fit() runs; None if there is nothing to fit
    window: ClassVar[str] = "400D"  # how much history fit() and decide() can see

    def fit(self, ctx: Context) -> Any:
        """Train on the data so far. The (picklable) result is saved and becomes ctx.fitted."""
        raise NotImplementedError

    def load(self, fitted: Any) -> Any:
        """Turn what fit() returned into what decide() uses. Called once per model, not per
        decision, so parse and check big models here. Raise to refuse one."""
        return fitted

    def schedule(self, fitted: Any) -> Schedule:
        """When decide() runs, for models whose fitted part brings its own schedule."""
        return self.when

    def prepare(self, start: pd.Timestamp, end: pd.Timestamp) -> None:
        """A backtest over this period begins: fetch inputs of your own for it here."""

    def ready(self, ctx: Context) -> None:
        """Raise StaleData if an input of your own has not arrived. The decision then waits.

        Called in paper and live trading only, again and again until it returns.
        """

    def decide(self, ctx: Context) -> Targets:
        """Target weights by symbol, as fractions of equity. Symbols left out go to zero.

        Return None to leave the portfolio alone, or {} to go flat.
        """
        raise NotImplementedError
