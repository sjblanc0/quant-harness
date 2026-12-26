"""Backtests that are kept, that start with a memory, and that run without a deployment."""

import json
import threading
import tomllib
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import pytest

from strata_harness import Costs, Synthetic, places, save_backtest, settings, simulate
from strata_harness.backtest import Result, backtest
from strata_harness.config import ConfigError, Workspace
from strata_harness.store import Store
from strata_harness.web import make_server
from tests.test_places import run, write

strata = pytest.importorskip("strata")

SYMBOLS = ["AAA", "BBB", "CCC", "DDD"]
RECIPE = """
name = "m"
decide = "daily at close+5m"
output.weights = "w"
pipes.bars = { fields = ["close"], per = "symbol", every = "1D" }
[layers]
r = { type = "return", of = "bars.close", bars = 3 }
book = { type = "long_short", of = "r", fraction = 0.25 }
"""
PLAIN = RECIPE + 'w = { type = "weights", of = "book" }\n'
# Weights that move slowly from what they were to what they should be.
SLOW = (
    RECIPE
    + """
smooth.type = "formula"
smooth.of = ["book", "memory.smooth"]
smooth.value = "book/20 + 19/20*memory.smooth"
w = { type = "weights", of = "smooth" }
[memory]
smooth = { layer = "smooth", per = "symbol", start = 0 }
"""
)
# Trades only if that is worth it, so its decisions depend on what it holds.
HOLDS = (
    RECIPE.replace(
        "[layers]",
        """
[pipes.held]
from = "portfolio"
per = "symbol"
every = "irregular"
fields = ["weight"]
[layers]""",
    )
    + """
w0.type = "formula"
w0.of = ["book", "held.weight"]
w0.value = "if(abs(book - held.weight) > 0.02, book, held.weight)"
w = { type = "weights", of = "w0" }
"""
)


def build(recipe, through="2023-12-29"):
    return strata.build(tomllib.loads(recipe), universe=SYMBOLS, through=through)


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setattr(places, "SYSTEM", tmp_path / "etc")
    monkeypatch.setenv("STRATA_HOME", str(tmp_path / "user"))
    root = tmp_path / "desk"
    root.mkdir()
    return Workspace(root)


def deploy(desk, recipe=PLAIN, extra="", name="m"):
    build(recipe).save(desk.root / f"{name}.sco")
    write(desk.root / "deployments" / f"{name}.toml", f'model = "{name}.sco"\n{extra}')
    return desk.deployment(name)


def frame(start="2022-06-01", end="2024-07-01"):
    start, end = (pd.Timestamp(t, tz="UTC") for t in (start, end))
    return Synthetic("1D").fetch(SYMBOLS, start, end)


DATES = ("2024-01-02", "2024-06-28")


def test_a_backtest_is_kept_and_listed(desk):
    deploy(desk)
    options = ("--start", DATES[0], "--end", DATES[1], "-w", desk.root)
    said = run("backtest", "m", "--note", "as it was", *options).output
    (about,) = desk.runs().list()
    assert about["id"] in said and about["note"] == "as it was"
    assert (about["start"], about["end"]) == DATES and about["model"] == "m.sco"
    runs = desk.runs()
    returns = runs.table(about["id"], "returns")
    assert len(returns) == about["metrics"]["days"] == 124
    assert (returns["at_2x"] <= returns["net"] + 1e-12).mean() > 0.9
    trades, weights = (runs.table(about["id"], t) for t in ("trades", "weights"))
    assert len(trades) == about["fills"] and set(weights["symbol"]) <= set(SYMBOLS)
    sold = (trades["qty"] * trades["price"]).abs().sum()
    assert about["metrics"]["turnover"] == pytest.approx(sold / 100_000 / 124 * 252, rel=0.1)
    assert "2024-01" in run("backtests", "-w", desk.root).output
    assert "No backtests" in run("backtests", "other", "-w", desk.root).output


def test_only_so_many_are_kept(desk):
    write(desk.root / "config.toml", "[storage]\nbacktests = 2\n")
    result = simulate(build(PLAIN), {"bars": frame()}, *DATES)
    ids = [save_backtest(result, "study", note=str(i), workspace=desk.root) for i in range(4)]
    assert len(set(ids)) == 4 and [r["note"] for r in desk.runs().list()] == ["3", "2"]
    with pytest.raises(ValueError, match="cannot be a name"):
        save_backtest(result, "../study", workspace=desk.root)


@pytest.mark.parametrize("recipe", [PLAIN, SLOW, HOLDS], ids=["plain", "remembers", "looks"])
def test_research_gives_the_same_as_a_deployment(desk, recipe):
    d = deploy(desk, recipe, "[limits]\nmax_gross = 1.5\n")  # weights that are held drift
    model = d.build_model()
    ours = backtest(model, d.build_market(model.window), *DATES, limits=d.build_limits())
    study = simulate(build(recipe), {"bars": frame()}, *DATES)
    pd.testing.assert_series_equal(study.returns, ours.returns)
    pd.testing.assert_frame_equal(study.weights, ours.weights)
    # Decisions are reused at higher costs only if they would have been the same.
    dearer = simulate(build(recipe), {"bars": frame()}, *DATES, costs=Costs().scaled(2), stress=())
    pd.testing.assert_series_equal(study.stressed[2.0], dearer.returns)


def test_a_walk_forward_test(desk):
    months = ["2024-02-29", "2023-12-29", "2024-04-30"]
    other = PLAIN.replace("fraction = 0.25", "fraction = 0.5")
    models = [build(other if m == months[0] else PLAIN, m) for m in months]
    result = simulate(models, {"bars": frame()}, *DATES)
    held = result.weights.groupby("time")["weight"].count()
    assert (held[:"2024-02-29"] == 2).all() and (held["2024-05-02":] == 2).all()
    assert (held["2024-03-02":"2024-04-30"] == 4).all()
    with pytest.raises(FileNotFoundError, match="start after that"):
        simulate(models, {"bars": frame()}, "2023-06-01", DATES[1])


def test_a_warm_up_gives_a_model_its_memory(desk):
    """Without it, a model that builds up its positions slowly starts from nothing."""
    data = {"bars": frame()}
    cold = simulate(build(SLOW), data, *DATES)
    warm = simulate(build(SLOW), data, *DATES, warm_up="365D")
    long = simulate(build(SLOW), data, "2023-01-03", DATES[1])

    def gross(result):
        weights = result.weights.set_index("time")["weight"].abs()
        return weights.groupby(level=0).sum()["2024-01-01":]

    assert gross(cold).iloc[0] < 0.1 < gross(warm).iloc[0]
    assert np.allclose(gross(warm), gross(long), atol=1e-6)
    assert warm.returns.index[0] == cold.returns.index[0] and len(warm.returns) == 124


def test_a_deployment_can_warm_up_before_its_first_start(desk):
    d, store = deploy(desk, SLOW, 'warm_up = "365D"\n'), Store()
    now = pd.Timestamp("2024-01-02 14:00", tz="UTC")
    e = d.build_engine(store, now)
    e.run_due(lambda: pd.Timestamp("2024-01-02 14:35", tz="UTC"))
    e.run_due(lambda: pd.Timestamp("2024-01-02 21:06", tz="UTC"))
    got = store.get(d.key, "targets")
    want = simulate(build(SLOW), {"bars": frame()}, *DATES, warm_up="365D").weights
    want = want[want["time"] == want["time"].min()]
    assert got == pytest.approx(dict(zip(want["symbol"], want["weight"], strict=True)), abs=1e-6)
    before = store.get(d.key, "model")
    d.build_engine(store, now + pd.Timedelta("1D"))
    assert store.get(d.key, "model") == before  # only the very first time


def test_mistakes_about_the_warm_up(desk):
    with pytest.raises(ConfigError, match="warm_up must be"):
        deploy(desk, extra='warm_up = "long"\n')


def test_another_file_and_collected_data(desk):
    d = deploy(desk)
    options = ("--start", DATES[0], "--end", DATES[1], "-w", desk.root)
    with pytest.raises(ConfigError, match="nothing was collected"):
        run("backtest", "m", "--collected", *options)
    run("collect", "m", "--since", "2023-10-01", "-w", desk.root)
    run("backtest", "m", *options)
    run("backtest", "m", "--collected", *options)
    other = desk.root / "other.sco"
    build(PLAIN.replace("fraction = 0.25", "fraction = 0.5")).save(other)
    run("backtest", "m", "--model", other, *options)
    third, second, first = desk.runs().list()
    assert second["settings"]["collected"] is True
    returns = [desk.runs().table(r["id"], "returns") for r in (first, second, third)]
    pd.testing.assert_frame_equal(returns[0], returns[1])
    assert not returns[0].equals(returns[2]) and third["model"].endswith("other.sco")
    assert d.model == "m.sco"


def test_prices_are_needed_to_trade():
    bars = frame()
    data = {"bars": bars[["time", "symbol", "close"]]}
    with pytest.raises(ValueError, match="pass prices"):
        simulate(build(PLAIN), data, *DATES)
    priced = simulate(build(PLAIN), data, *DATES, prices=bars[["time", "symbol", "open", "close"]])
    whole = simulate(build(PLAIN), {"bars": bars}, *DATES)
    pd.testing.assert_series_equal(priced.returns, whole.returns)
    with pytest.raises(ValueError, match="no such pipe"):
        simulate(build(PLAIN), {"bars": bars, "nope": bars}, *DATES)


def test_the_pages(desk):
    deploy(desk)
    run("backtest", "m", "--start", DATES[0], "--end", DATES[1], "-w", desk.root)
    empty = Result(pd.Series([1.0, 1.0], index=pd.to_datetime(["2024-01-02", "2024-01-03"],
                   utc=True)), pd.Series([0.0], index=pd.to_datetime(["2024-01-03"])),
                   {"days": 1, "sharpe": None, "total_return": 0.0}, 0,
                   trades=pd.DataFrame(columns=["time", "symbol", "qty", "price", "cost"]),
                   weights=pd.DataFrame(columns=["time", "symbol", "weight"]),
                   events=pd.DataFrame(columns=["time", "kind", "status", "detail"]))  # fmt: skip
    idle = save_backtest(empty, "idle", workspace=desk.root)
    server = make_server(desk, settings.UI | {"port": 0})
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path):
        url = f"http://127.0.0.1:{server.server_address[1]}{path}"
        with urllib.request.urlopen(url, timeout=10) as answer:
            return answer.read()

    try:
        assert get("/backtests") == get("/b/anything") == get("/")
        found = json.loads(get("/api/backtests"))["backtests"]
        assert [r["name"] for r in found] == ["idle", "m"] and len(found[1]["curve"]["t"]) > 50
        told = json.loads(get(f"/api/backtest?id={found[1]['id']}"))
        assert told["breakdowns"]["month"][0]["sharpe_2x"] is not None
        assert sum(abs(w) for w in told["targets"].values()) == pytest.approx(1)
        assert len(told["trades"]) == 100 and told["trades"][0]["time"] > told["trades"][-1]["time"]
        assert json.loads(get(f"/api/backtest?id={idle}"))["targets"] == {}
        series = json.loads(get("/api/deployment?name=m"))["series"]
        assert series["backtest"]["id"] == found[1]["id"]
        for bad in ("nope", "../m", "..%2F..", ""):
            with pytest.raises(urllib.error.HTTPError) as problem:
                get(f"/api/backtest?id={bad}")
            assert problem.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
