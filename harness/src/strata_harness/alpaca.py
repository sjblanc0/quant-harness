"""Alpaca: US stock data, and a brokerage account in paper or live mode.

Keys come from the environment: ALPACA_PAPER_KEY and ALPACA_PAPER_SECRET, or ALPACA_LIVE_KEY
and ALPACA_LIVE_SECRET. The two are never interchangeable.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Any

import pandas as pd

from .broker import Account, Activity, Fill, Order, OrderRejected, OrderState
from .data import FIELDS
from .schedule import Calendar
from .schedule import calendar as get_calendar

DATA_URL = "https://data.alpaca.markets"
TRADE_URL = {False: "https://paper-api.alpaca.markets", True: "https://api.alpaca.markets"}


class AlpacaError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(f"Alpaca answered {status}: {message}")
        self.status = status


class Client:
    def __init__(self, base: str, live: bool):
        prefix = "ALPACA_LIVE" if live else "ALPACA_PAPER"
        try:
            key, secret = os.environ[f"{prefix}_KEY"], os.environ[f"{prefix}_SECRET"]
        except KeyError as missing:
            raise RuntimeError(f"set {prefix}_KEY and {prefix}_SECRET") from missing
        self.base = base
        self.headers = {
            "APCA-API-KEY-ID": key,
            "APCA-API-SECRET-KEY": secret,
            "Content-Type": "application/json",
        }

    def __call__(self, method: str, path: str, body: dict | None = None, **query) -> Any:
        url = f"{self.base}{path}"
        if query := {k: v for k, v in query.items() if v is not None}:
            url += "?" + urllib.parse.urlencode(query)
        data = json.dumps(body).encode() if body else None
        # Repeating an order is safe: its client_order_id is only ever accepted once.
        # A large book passes the limit on requests per minute, so that wait has to be long.
        for wait in (1, 3, 15, 30, 30, None):
            request = urllib.request.Request(url, data, self.headers, method=method)
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    return json.loads(response.read() or "null")
            except urllib.error.HTTPError as problem:
                busy = problem.code == 429 or (problem.code >= 500 and wait in (1, 3))
                if wait is None or not busy:
                    message = problem.read().decode(errors="replace")[:300]
                    raise AlpacaError(problem.code, message) from problem
            except (urllib.error.URLError, TimeoutError):
                if wait not in (1, 3):
                    raise
            time.sleep(wait)


class AlpacaData:
    """Bars adjusted for splits and dividends. ``feed`` is "iex" (free) or "sip" (all venues)."""

    fields = FIELDS
    settle = pd.Timedelta("5s")  # a bar can still change just after it ends

    def __init__(
        self, freq: str = "1D", feed: str = "iex", live: bool = False, url: str = DATA_URL
    ):
        self.freq, self.feed = freq, feed
        minutes = pd.Timedelta(freq) // pd.Timedelta("1min")
        if freq != "1D" and (minutes < 1 or 30 % minutes):
            # Longer bars start on the hour, so the first would mix in pre-market trades.
            raise ValueError(f"freq {freq!r}: use 1D, or 1m, 5m, 10m, 15m or 30m")
        self.timeframe = "1Day" if freq == "1D" else f"{minutes}Min"
        self.call = Client(url, live)

    def fetch(self, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        # Thousands of symbols do not fit in one address.
        groups = [symbols[i : i + 200] for i in range(0, len(symbols), 200)]
        rows = [row for group in groups for row in self._rows(group, start, end)]
        frame = pd.DataFrame(rows, columns=["time", "symbol", *FIELDS])
        frame = frame.assign(time=pd.to_datetime(frame["time"], utc=True))
        if self.freq == "1D":
            return frame
        settled = pd.Timestamp.now("UTC") - self.settle - pd.Timedelta(self.freq)
        return frame[frame["time"] <= settled]

    def _rows(self, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp) -> list[tuple]:
        rows, page = [], None
        while True:
            answer = self.call(
                "GET", "/v2/stocks/bars",
                symbols=",".join(symbols), timeframe=self.timeframe, adjustment="all",
                feed=self.feed, limit=10_000, page_token=page,
                start=start.isoformat(), end=end.isoformat(),
            )  # fmt: skip
            for symbol, bars in (answer["bars"] or {}).items():
                rows += [(b["t"], symbol, b["o"], b["h"], b["l"], b["c"], b["v"]) for b in bars]
            page = answer.get("next_page_token")
            if not page:
                return rows


class AlpacaQuotes:
    """The bid and ask that stood at the end of each bar.

    Alpaca has no such series, so this takes one request for each symbol and bar. That suits the
    newest bar in live trading. For a backtest, collect quotes in a parquet file instead.
    """

    fields = ("bid", "ask")
    most = 5_000  # requests in one go

    def __init__(
        self,
        freq: str = "1m",
        feed: str = "iex",
        stands: str = "5m",  # an older quote no longer counts
        calendar: str = "XNYS",
        live: bool = False,
        url: str = DATA_URL,
    ):
        if freq == "irregular":
            raise ValueError("Alpaca quotes are taken at the end of bars: use a freq such as 1m")
        self.freq, self.feed, self.stands = freq, feed, pd.Timedelta(stands)
        self.cal = get_calendar(calendar)
        self.call = Client(url, live)

    def fetch(self, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        bars = []
        for session, (opened, closed) in self.cal.between(start, end).iterrows():
            if self.freq == "1D":
                bars.append((session, closed))
                continue
            step = pd.Timedelta(self.freq)
            begins = pd.date_range(opened, closed, freq=step, inclusive="left")
            bars += [(t, min(t + step, closed)) for t in begins if t >= start]
        wanted = [(s, *bar) for bar in bars if bar[1] <= end for s in symbols]
        if len(wanted) > self.most:
            raise ValueError(
                f"{len(wanted):,} quotes would take as many requests to Alpaca, over the limit of "
                f"{self.most:,}: collect them in a parquet file for backtests and long histories"
            )
        with ThreadPoolExecutor(8) as pool:
            rows = [row for row in pool.map(lambda w: self._standing(*w), wanted) if row]
        return pd.DataFrame(rows, columns=["time", "symbol", "bid", "ask"])

    def _standing(self, symbol: str, bar: pd.Timestamp, end: pd.Timestamp) -> tuple | None:
        until = end - pd.Timedelta("1ns")  # both ends count, and the next bar has its own
        answer = self.call(
            "GET", "/v2/stocks/quotes",
            symbols=symbol, feed=self.feed, sort="desc", limit=1,
            start=(end - self.stands).isoformat(), end=until.isoformat(),
        )  # fmt: skip
        quotes = (answer["quotes"] or {}).get(symbol)
        if not quotes:
            return None
        bid, ask = quotes[0]["bp"], quotes[0]["ap"]
        # One side can be empty (0), and the two can cross for a moment.
        return (bar, symbol, bid, ask) if 0 < bid < ask else None


class AlpacaBroker:
    """Orders for the regular session. Anything sent after the close waits for the next open.

    A deployment uses the whole account, so give each one its own.
    """

    can_flip = False
    fractional_shorts = False

    def __init__(self, live: bool = False, fractional: bool = False, url: str | None = None):
        self.live, self.fractional = live, fractional
        self.call = Client(url or TRADE_URL[live], live)
        account = self.call("GET", "/v2/account")
        self.id = f"alpaca:{account['account_number']}"
        latest = self._activities(direction="desc", page_size=1)
        self.seen = latest[0]["id"] if latest else None  # fills up to here are not ours
        self.reading: tuple[pd.Timestamp | None, float | None] = None, None

    @property
    def kinds(self) -> tuple[str, ...]:
        """Auctions do not take fractions of a share."""
        return ("market", "limit") if self.fractional else ("market", "limit", "open", "close")

    def hold(self, kind: str, at: pd.Timestamp, cal: Calendar) -> pd.Timestamp:
        """Alpaca refuses orders for an auction from shortly before it until 7 pm in New York."""
        local = at.tz_convert("America/New_York")
        begins = local.normalize() + pd.Timedelta("9h28min")
        if kind == "close":
            begins = local.normalize() + pd.Timedelta("15h50min")
            hours = cal.between(at, at)
            if len(hours):  # earlier on half days
                begins = min(begins, hours["close"].iloc[0] - pd.Timedelta("10min"))
        again = pd.Timestamp(f"{local.date()} 19:01", tz="America/New_York")
        # A minute to spare on both sides, since clocks differ.
        return again.tz_convert("UTC") if begins - pd.Timedelta("1min") <= at < again else at

    def orders(self, ids: list[str], since: pd.Timestamp) -> dict[str, OrderState]:
        wanted, found, seen = set(ids), {}, set()
        after = since - pd.Timedelta("1min")
        while wanted - set(found):
            page = self.call(
                "GET", "/v2/orders", status="all", direction="asc", limit=500,
                after=after.isoformat(),
            )  # fmt: skip
            new = [o for o in page if o["id"] not in seen]
            seen |= {o["id"] for o in new}
            found |= {o["client_order_id"]: _state(o) for o in new}
            if len(page) < 500 or not new:
                break
            after = pd.Timestamp(page[-1]["submitted_at"]) - pd.Timedelta("1ms")
        for id in wanted - set(found):  # one that was just sent may be missing from the list
            try:
                order = self.call("GET", "/v2/orders:by_client_order_id", client_order_id=id)
            except AlpacaError as problem:
                if problem.status != 404:
                    raise
            else:
                found[id] = _state(order)
        return {id: found[id] for id in ids if id in found}

    def _activities(self, **query) -> list[dict]:
        return self.call("GET", "/v2/account/activities/FILL", **query)

    def account(self) -> Account:
        account = self.call("GET", "/v2/account")
        if account.get("trading_blocked") or account.get("account_blocked"):
            raise RuntimeError("Alpaca has blocked trading on this account")
        held = {p["symbol"]: float(p["qty"]) for p in self.call("GET", "/v2/positions")}
        return Account(float(account["cash"]), float(account["equity"]), held)

    def sync(self, bars, now: pd.Timestamp) -> Activity:
        fills = []
        while page := self._activities(direction="asc", page_size=100, page_token=self.seen):
            for f in page:
                sign = 1 if f["side"] == "buy" else -1
                at = pd.Timestamp(f["transaction_time"])
                fills.append(
                    Fill(f["id"], at, f["symbol"], sign * float(f["qty"]), float(f["price"]))
                )
            self.seen = page[-1]["id"]
        account = self.account()
        # Asked every minute, the answer is the same all night: report changes, and once an hour.
        time, equity = self.reading
        if account.equity == equity and now - time < pd.Timedelta("1h"):
            return Activity(fills, [], account.positions)
        self.reading = now, account.equity
        return Activity(fills, [(now, account.equity)], account.positions)

    def submit(self, order: Order) -> None:
        body = {
            "symbol": order.symbol,
            "qty": f"{abs(order.qty):.9f}".rstrip("0").rstrip("."),
            "side": "buy" if order.qty > 0 else "sell",
            "type": "limit" if order.kind == "limit" else "market",
            "time_in_force": {"open": "opg", "close": "cls"}.get(order.kind, "day"),
            "client_order_id": order.id,
        }
        if order.kind == "limit":
            body["limit_price"] = _tick(order.limit, up=order.qty < 0)
        try:
            self.call("POST", "/v2/orders", body)
        except AlpacaError as problem:
            if problem.status == 422 and "client_order_id" in str(problem):
                return  # it was already accepted
            if problem.status in (403, 422):
                raise OrderRejected(str(problem)) from problem
            raise

    def cancel(self) -> None:
        self.call("DELETE", "/v2/orders")

    def save(self) -> dict:
        return {"account": self.id, "seen": self.seen}

    def restore(self, state: dict) -> None:
        if state["account"] != self.id:
            raise RuntimeError(f"keys are for {self.id}, but the history is {state['account']}")
        self.seen = state["seen"]


ENDED = {"filled", "canceled", "expired", "rejected", "replaced", "done_for_day"}


def _state(order: dict) -> OrderState:
    """What Alpaca says about an order."""
    sign = 1 if order["side"] == "buy" else -1
    filled, price = float(order.get("filled_qty") or 0), order.get("filled_avg_price")
    status = order["status"]
    detail = status if status in ENDED - {"filled"} else ""
    return OrderState(status not in ENDED, sign * filled, float(price) if price else None, detail)


def _tick(price: float, up: bool) -> str:
    """Whole cents, or hundredths of one below a dollar, and never worse than asked for."""
    step = Decimal("0.01") if price >= 1 else Decimal("0.0001")
    exact = Decimal(str(round(price, 8)))
    return str(exact.quantize(step, ROUND_CEILING if up else ROUND_FLOOR))
