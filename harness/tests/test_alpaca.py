"""The Alpaca adapter against a small stand-in for its API."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest

from strata_harness import Calendar, Market, Order, OrderRejected
from strata_harness.alpaca import AlpacaBroker, AlpacaData, AlpacaError, AlpacaQuotes

NOW = pd.Timestamp("2024-06-03 20:05Z")


class FakeAlpaca:
    def __init__(self):
        self.orders, self.fills, self.positions, self.requests = {}, [], {}, []
        self.fail_next, self.quotes = 0, {}
        self.states, self.unlisted = {}, set()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def handle_any(self):
                url = urlsplit(self.path)
                query = {k: v[0] for k, v in parse_qs(url.query).items()}
                body = json.loads(
                    self.rfile.read(int(self.headers.get("Content-Length") or 0)) or "{}"
                )
                fake.requests.append((self.command, url.path, query, dict(self.headers)))
                if fake.fail_next:
                    fake.fail_next -= 1
                    status, answer = 503, {"message": "busy"}
                else:
                    status, answer = fake.answer(self.command, url.path, query, body)
                data = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_DELETE = handle_any  # noqa: N815

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, method, path, query, body):
        if path == "/v2/account":
            return 200, {"account_number": "PA1", "cash": "1000", "equity": "2500.5"}
        if path == "/v2/positions":
            return 200, [{"symbol": s, "qty": str(q)} for s, q in self.positions.items()]
        if path == "/v2/account/activities/FILL":
            fills = list(self.fills)
            if query["direction"] == "desc":
                return 200, fills[::-1][: int(query["page_size"])]
            ids = [f["id"] for f in fills]
            after = ids.index(query["page_token"]) + 1 if "page_token" in query else 0
            return 200, fills[after : after + int(query["page_size"])]
        if path == "/v2/orders" and method == "DELETE":
            return 207, []
        if path == "/v2/orders:by_client_order_id":
            id = query["client_order_id"]
            return (200, self.told(id)) if id in self.orders else (404, {"message": "not found"})
        if path == "/v2/orders" and method == "GET":
            found = [self.told(id) for id in self.orders if id not in self.unlisted]
            after = pd.Timestamp(query["after"])
            found = [o for o in found if pd.Timestamp(o["submitted_at"]) > after]
            return 200, found[: int(query["limit"])]
        if path == "/v2/orders":
            if body["symbol"] == "POOR":
                return 403, {"message": "insufficient buying power"}
            if body["client_order_id"] in self.orders:
                return 422, {"message": "client_order_id must be unique"}
            self.orders[body["client_order_id"]] = body
            return 200, {}
        if path == "/v2/stocks/bars":
            page = int(query.get("page_token", 0))
            symbol = query["symbols"].split(",")[page]
            bar = {"o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 9}
            times = ["2024-06-03T12:00:00Z", "2024-06-03T13:30:00Z", "2024-06-03T19:55:00Z"]
            more = str(page + 1) if page + 1 < len(query["symbols"].split(",")) else None
            return 200, {
                "bars": {symbol: [{"t": t, **bar} for t in times]},
                "next_page_token": more,
            }
        if path == "/v2/stocks/quotes":
            start, end = pd.Timestamp(query["start"]), pd.Timestamp(query["end"])
            found = [q for q in self.quotes.get(query["symbols"], []) if start <= q[0] <= end]
            found = sorted(found, reverse=query["sort"] == "desc")[: int(query["limit"])]
            rows = [{"t": t.isoformat(), "bp": bid, "ap": ask} for t, bid, ask in found]
            return 200, {"quotes": {query["symbols"]: rows} if rows else {}}
        return 404, {"message": path}

    def told(self, id):
        number = list(self.orders).index(id)
        return {
            "id": f"alpaca-{number}", "client_order_id": id, "side": self.orders[id]["side"],
            "submitted_at": (NOW + pd.Timedelta(milliseconds=number // 3)).isoformat(),
            "status": "new", "filled_qty": "0", "filled_avg_price": None, **self.states.get(id, {}),
        }  # fmt: skip

    def fill(self, side, qty, symbol="SPY"):
        self.fills.append(
            {
                "id": f"f{len(self.fills)}", "side": side, "qty": str(qty), "price": "10",
                "symbol": symbol, "transaction_time": "2024-06-03T13:30:00Z",
            }
        )  # fmt: skip


@pytest.fixture
def fake(monkeypatch):
    for name in ("PAPER_KEY", "PAPER_SECRET", "LIVE_KEY", "LIVE_SECRET"):
        monkeypatch.setenv(f"ALPACA_{name}", name.lower())
    monkeypatch.setattr("time.sleep", lambda s: None)
    api = FakeAlpaca()
    yield api
    api.server.shutdown()
    api.server.server_close()


def order(qty, symbol="SPY", id="d-1-SPY"):
    return Order(id, NOW, symbol, qty, 10.0)


def test_orders_are_market_day_orders_and_never_doubled(fake):
    broker = AlpacaBroker(url=fake.url)
    broker.submit(order(-3.5))
    broker.submit(order(-3.5))
    assert fake.orders == {
        "d-1-SPY": {
            "symbol": "SPY", "qty": "3.5", "side": "sell", "type": "market",
            "time_in_force": "day", "client_order_id": "d-1-SPY",
        }
    }  # fmt: skip
    with pytest.raises(OrderRejected, match="buying power"):
        broker.submit(order(1, "POOR", "d-1-POOR"))


def test_only_fills_after_the_start_count_and_each_counts_once(fake):
    fake.fill("buy", 99)
    broker = AlpacaBroker(url=fake.url)
    assert broker.sync(None, NOW).fills == []
    for _ in range(150):  # more than one page
        fake.fill("sell_short", 2)
    activity = broker.sync(None, NOW)
    assert len(activity.fills) == 150 and activity.fills[0].qty == -2
    again = AlpacaBroker(url=fake.url)
    again.restore(broker.save())
    assert again.sync(None, NOW).fills == []


def test_equity_is_reported_when_it_changes_or_hourly(fake):
    broker = AlpacaBroker(url=fake.url)
    counts = [
        len(broker.sync(None, NOW + pd.Timedelta(minutes=m)).equity) for m in (0, 1, 2, 61, 62)
    ]
    assert counts == [1, 0, 0, 1, 0]


def test_paper_and_live_use_their_own_keys(fake):
    for live, key in ((False, "paper_key"), (True, "live_key")):
        AlpacaBroker(live=live, url=fake.url)
        headers = {k.lower(): v for k, v in fake.requests[-1][3].items()}
        assert headers["apca-api-key-id"] == key


def test_history_belongs_to_one_account(fake):
    broker = AlpacaBroker(url=fake.url)
    with pytest.raises(RuntimeError, match="history"):
        broker.restore({"account": "alpaca:OTHER", "seen": None})


def test_busy_answers_are_retried_then_reported(fake):
    broker = AlpacaBroker(url=fake.url)
    fake.fail_next = 2
    assert broker.account().equity == 2500.5
    fake.fail_next = 3
    with pytest.raises(AlpacaError, match="503"):
        broker.account()


def test_bars_are_paged_and_cut_to_the_regular_session(fake):
    source = AlpacaData("5m", url=fake.url)
    market = Market(source, ["SPY", "QQQ"], Calendar(), "5D")
    market.load(NOW, NOW)
    assert [f"{t:%H:%M}" for t in market.bars.end] == ["13:35", "20:00"]  # pre-market is dropped
    assert market.bars.close.notna().all().all()
    assert fake.requests[0][2]["timeframe"] == "5Min"
    with pytest.raises(ValueError, match="30m"):
        AlpacaData("1h", url=fake.url)


def test_quotes_are_the_ones_standing_when_a_bar_ends(fake):
    def at(clock):
        return pd.Timestamp(f"2024-06-03 {clock}", tz="UTC")

    fake.quotes = {
        # Replaced within the bar; and one exactly at its end, which belongs to the next.
        "SPY": [(at("14:00:10"), 10, 11), (at("14:00:50"), 12, 13), (at("14:01"), 90, 91)],
        "OLD": [(at("13:58"), 5, 6)],  # still stands
        "GONE": [(at("13:50"), 5, 6)],
        "HALF": [(at("14:00:20"), 5, 0)],
        "CROSSED": [(at("14:00:20"), 6, 5)],
    }
    feed = AlpacaQuotes("1m", url=fake.url)
    rows = feed.fetch([*fake.quotes, "NONE"], at("14:00"), at("14:01:30"))
    assert rows.to_numpy().tolist() == [[at("14:00"), "SPY", 12, 13], [at("14:00"), "OLD", 5, 6]]
    assert len(fake.requests) == 6  # the bar from 14:01 has not ended
    with pytest.raises(ValueError, match="parquet"):
        feed.fetch(["SPY"], at("14:00") - pd.Timedelta("30D"), at("14:01"))


def test_kinds_of_orders(fake):
    broker = AlpacaBroker(url=fake.url)
    broker.submit(Order("a", NOW, "SPY", 2, 10.0, "limit", 10.0199))
    broker.submit(Order("b", NOW, "SPY", -2, 10.0, "limit", 10.0101))
    broker.submit(Order("c", NOW, "SPY", 2, 0.5, "limit", 0.50019))
    broker.submit(Order("d", NOW, "SPY", 2, 10.0, "open"))
    broker.submit(Order("e", NOW, "SPY", 2, 10.0, "close"))
    sent = [(o["type"], o["time_in_force"], o.get("limit_price")) for o in fake.orders.values()]
    assert sent == [
        ("limit", "day", "10.01"), ("limit", "day", "10.02"), ("limit", "day", "0.5001"),
        ("market", "opg", None), ("market", "cls", None),
    ]  # fmt: skip
    assert (
        "close" in broker.kinds and "close" not in AlpacaBroker(fractional=True, url=fake.url).kinds
    )


def test_what_became_of_orders(fake):
    broker = AlpacaBroker(url=fake.url)
    ids = [f"o{i}" for i in range(1203)]  # more than two pages
    for id in ids:
        broker.submit(order(-3, id=id))
    fake.states["o0"] = {"status": "filled", "filled_qty": "3", "filled_avg_price": "9.5"}
    fake.states["o1"] = {"status": "canceled", "filled_qty": "1", "filled_avg_price": "9"}
    fake.unlisted = {"o7"}  # sent a moment ago
    states = broker.orders([*ids, "never"], NOW)
    assert len(states) == 1203
    assert (states["o0"].open, states["o0"].filled, states["o0"].price) == (False, -3, 9.5)
    assert (states["o1"].open, states["o1"].filled, states["o1"].detail) == (False, -1, "canceled")
    assert states["o2"].open and states["o7"].open and states["o2"].price is None


@pytest.mark.parametrize(
    "kind, day, clock, until",
    [
        ("open", "2024-06-03", "09:26", None),
        ("open", "2024-06-03", "09:27", "19:01"),
        ("open", "2024-06-03", "16:05", "19:01"),
        ("open", "2024-06-03", "19:01", None),
        ("close", "2024-06-03", "15:45", None),
        ("close", "2024-06-03", "15:50", "19:01"),
        ("close", "2024-07-03", "12:45", None),  # closes at 13:00
        ("close", "2024-07-03", "12:55", "19:01"),
    ],
)
def test_orders_for_an_auction_wait_until_alpaca_takes_them(fake, kind, day, clock, until):
    def ny(clock):
        return pd.Timestamp(f"{day} {clock}", tz="America/New_York")

    found = AlpacaBroker(url=fake.url).hold(kind, ny(clock).tz_convert("UTC"), Calendar())
    assert found == ny(until or clock)
