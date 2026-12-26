"""Training Strata models: a command gets the collected data, and its model takes over."""

import json
import sys
import textwrap
import threading
import time
import tomllib

import pandas as pd
import pytest

from strata_harness import backtest, daemon, places, training
from strata_harness.collector import collect, wanted
from strata_harness.config import ConfigError, Workspace
from strata_harness.exported import Loaded
from strata_harness.schedule import calendar, refit_schedule
from strata_harness.store import Store
from tests.test_places import run, write

strata = pytest.importorskip("strata")

SYMBOLS = ["AAA", "BBB", "CCC"]
CAL = calendar("XNYS")
RECIPE = """
name = "m"
decide = "daily at close+5m"
output.weights = "book"
pipes.bars = { fields = ["price"], per = "symbol", every = "1D" }
[layers]
r = { type = "return", of = "bars.price", bars = 2 }
score = { type = "linear", of = ["r"], data = "score" }
book = { type = "long_short", of = "score", fraction = 0.34 }
"""
TRAIN = """
import json, os, sys
import strata

job = strata.job()
bars = job.read("bars")
print("rows", len(bars), "from", bars["time"].min(), "keys", "ALPACA_LIVE_KEY" in os.environ)
before = json.loads(job.current().describe())["recipe"]
weight = float(bars["time"].dt.date.nunique())
job.save(strata.build(
    before, universe=job.symbols, through=job.through,
    data={"score": strata.linear(["r"], [weight], offset=job.options.get("offset", 0.0))},
))
"""


def at(text):
    return pd.Timestamp(text, tz="UTC")


def compiled(root, through="2024-05-31", weight=-1.0, name="m.sco"):
    data = {"score": strata.linear(["r"], [weight])}
    strata.build(tomllib.loads(RECIPE), universe=SYMBOLS, through=through, data=data).save(
        root / name
    )


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setattr(places, "SYSTEM", tmp_path / "etc")
    monkeypatch.setenv("STRATA_HOME", str(tmp_path / "user"))
    monkeypatch.setenv("ALPACA_LIVE_KEY", "secret")
    root = tmp_path / "desk"
    write(root / "train.py", TRAIN)
    compiled(root)
    return Workspace(root)


def deploy(desk, extra="", script=None, when="daily at close+2h"):
    if script is not None:
        write(desk.root / "train.py", textwrap.dedent(script))
    write(
        desk.root / "deployments" / "m.toml",
        f'model = "m.sco"\n[feeds.bars]\nuse = "synthetic"\nfields = {{ price = \'close\' }}\n'
        f"[refit]\nrun = '{sys.executable} train.py'\nwhen = \"{when}\"\n{extra}",
    )
    return desk.deployment("m")


def weights(engine):
    """The weight of the linear layer tells which model is in charge."""
    layers = engine.fitted.model.layers
    view = {"bars": {"price": pd.DataFrame([[1.0] * 3, [1.0] * 3, [1.1, 1.2, 1.3]]).to_numpy()}}
    return round(float(layers(view)["score"][0] / layers(view)["r"][0]), 6)


def fits(engine):
    rows = engine.store.rows("events", engine.key)
    return [(e["at"][5:16], e["status"], e["detail"]) for e in rows if e["kind"] == "fit"][::-1]


def test_a_deployment_trains_on_what_it_collected(desk):
    d = deploy(desk, "offset = 0.0")
    e = d.build_engine(Store(), at("2024-06-03 13:00"))
    e.run_due(lambda: at("2024-06-03 13:10"))
    assert weights(e) == -1  # it starts with the file
    e.run_due(lambda: at("2024-06-03 22:00"))
    e.wait()
    assert fits(e)[-1][:2] == ("06-03T22:00", "done"), fits(e)
    log = (desk.data / "training" / "m@paper.log").read_text()
    days = weights(e)
    assert days >= 5 and f"rows {int(days) * 3} from" in log and "keys False" in log
    assert e.fitted.model.through == "2024-06-03"
    e.run_due(lambda: at("2024-06-04 13:00"))  # the daily look for a new file changes nothing
    assert fits(e)[-1] == ("06-04T12:45", "done", "no new file") and weights(e) == days
    e.run_due(lambda: at("2024-06-04 22:00"))
    e.wait()
    assert weights(e) == days + 1  # what was collected since then is part of it
    assert not list((desk.data / "training").glob("job-*"))


def test_a_script_trains_in_the_module_that_it_imports(desk):
    write(
        desk.root / "day.strata",
        "from training import score_model, symbols, through\n"
        'model(name="m", decide="daily at close+5m", universe=symbols, through=through)\n'
        'bars = pipe("price", per="symbol", every="1D")\n'
        "r = change(bars.price, 2)\n"
        "score = score_model(r)\n"
        "output(weights=long_short(score, 0.34))\n",
    )
    write(
        desk.root / "training.py",
        "import strata\n"
        "job = strata.job()\n"
        "symbols, through = job.symbols, job.through\n"
        "days = job.read('bars')['time'].dt.date.nunique()\n"
        "score_model = strata.linear(['r'], [days])\n",
    )
    command = """
        from pathlib import Path
        import strata
        strata.job().save(strata.build(Path("day.strata")))
    """
    e = deploy(desk, script=command).build_engine(Store(), at("2024-06-03 13:00"))
    e.run_due(lambda: at("2024-06-03 13:10"))
    e.run_due(lambda: at("2024-06-03 22:00"))
    e.wait()
    assert fits(e)[-1][:2] == ("06-03T22:00", "done"), fits(e)
    assert weights(e) >= 5 and e.fitted.model.through == "2024-06-03"


def test_a_new_file_comes_before_what_was_trained(desk):
    d, store = deploy(desk), Store()
    e = d.build_engine(store, at("2024-06-03 13:00"))
    e.run_due(lambda: at("2024-06-03 13:10"))
    e.run_due(lambda: at("2024-06-03 22:00"))
    e.wait()
    compiled(desk.root, weight=77.0)
    e = desk.deployment("m").build_engine(store, at("2024-06-04 12:00"))  # restarted
    assert weights(e) > 0 and weights(e) != 77
    e.run_due(lambda: at("2024-06-04 12:45"))
    assert weights(e) == 77
    store.set(e.key, "refit", True)
    e.run_due(lambda: at("2024-06-04 13:00"))
    e.wait()
    assert weights(e) not in (77, -1)  # asking for a refit trains, if the file is the same


@pytest.mark.parametrize(
    "script, status, said",
    [
        ("print('not enough data yet')", "done", "the training left no new model"),
        ("raise ValueError('it did not converge')", "failed", "it did not converge"),
        ("import strata; j = strata.job(); (j._folder / 'new.sco').write_text('x')",
         "failed", "ValueError"),
        ("import strata; j = strata.job(); m = j.current()\n"
         "import json; r = json.loads(m.describe())['recipe']\n"
         "j.save(strata.build(r, universe=j.symbols, through='2024-06-04',"
         " data={'score': strata.linear(['r'], [5.0])}))", "failed", "the data ends on 2024-06-03"),
        ("import time; time.sleep(60)", "failed", "stopped after"),
    ],
)  # fmt: skip
def test_whatever_goes_wrong_the_current_model_stays(desk, script, status, said):
    d = deploy(desk, 'timeout = "3s"' if "sleep" in script else "", script)
    e = d.build_engine(Store(), at("2024-06-03 13:00"))
    e.run_due(lambda: at("2024-06-03 13:10"))
    e.run_due(lambda: at("2024-06-03 22:00"))
    e.wait()
    assert fits(e)[-1][1] == status and said in fits(e)[-1][2]
    assert weights(e) == -1 and not training._running


def test_a_command_ends_with_the_daemon(desk, tmp_path):
    """Even what the command itself started."""
    script = f"""
        import subprocess, sys, time
        subprocess.Popen([sys.executable, "-c",
            "import time; time.sleep(4); open({str(tmp_path / "alive")!r}, 'w')"])
        open({str(tmp_path / "begun")!r}, "w")
        time.sleep(60)
    """
    trainer = deploy(desk, script=script).build_trainer()
    thread = threading.Thread(target=lambda: pytest.raises(RuntimeError, trainer.train,
                              at("2024-06-03 22:00"), None), daemon=True)  # fmt: skip
    thread.start()
    for _ in range(200):
        if (tmp_path / "begun").exists():
            break
        time.sleep(0.05)
    training._stop_all()
    thread.join(10)
    time.sleep(4.2)
    assert not thread.is_alive() and not (tmp_path / "alive").exists()


def test_a_backtest_trains_as_it_would_have(desk):
    d = deploy(desk, 'history = "200D"', when="monthly at close+2h")
    ((name, w),) = wanted([d], desk.archive()).items()
    collect(w, desk.archive().dataset(w.about), at("2024-06-12 21:00"), since=at("2023-06-01"))
    model = d.build_model()
    seen = []
    model.load = lambda data, real=model.load: seen.append(real(data)) or seen[-1]
    backtest(model, d.build_market(model.window), "2024-03-20", "2024-06-10", stress=())
    assert [m.model.through for m in seen] == ["2024-03-19", "2024-03-28", "2024-04-30",
                                              "2024-05-31"]  # fmt: skip
    assert all(isinstance(m, Loaded) for m in seen)
    assert not (desk.data / "training" / "m@paper.json").exists()  # it leaves the real one alone


def test_training_by_hand(desk):
    deploy(desk, script=TRAIN + "\nprint('hello')")
    out = desk.root / "new.sco"
    assert "trained through" in run("train", "m", "-o", out, "-w", desk.root).output
    assert strata.load(out).through > "2024-05-31"
    inputs = desk.root / "inputs"
    assert "bars through" in run("train", "m", "--inputs", inputs, "-w", desk.root).output
    job = strata.job(inputs)
    assert job.pipes == ["bars"] and job.symbols == SYMBOLS and job.options == {}
    rows = job.read("bars", ["time", "symbol", "price"])
    assert (
        list(rows.columns) == ["time", "symbol", "price"] and rows["time"].is_monotonic_increasing
    )
    assert "open" in job.read("bars") and "close" not in job.read("bars")  # the pipe's names
    assert job.current().through == "2024-05-31"
    with pytest.raises(KeyError, match="has no"):
        job.read("bars", ["close"])
    with pytest.raises(ConfigError, match="there already"):
        run("train", "m", "--inputs", inputs, "-w", desk.root)
    write(desk.root / "deployments" / "m.toml", 'model = "m.sco"\n')
    with pytest.raises(ConfigError, match="no command"):
        run("train", "m", "-w", desk.root)


def test_what_a_job_says(desk):
    trainer = deploy(desk).build_trainer()
    about = trainer.prepare(desk.root / "job", at("2024-06-04 15:00"))
    assert json.loads((desk.root / "job" / "job.json").read_text()) == about
    assert about["through"] == "2024-06-03"  # that session has ended, this one has not
    assert about["pipes"]["bars"] | {"columns": 0} == {
        "folder": "inputs/bars", "every": "1D", "per": "symbol", "columns": 0,
    }  # fmt: skip


@pytest.mark.parametrize(
    "refit, message",
    [
        ('run = "x"', "needs a schedule"),
        ('run = "x"\nwhen = "often"', "use daily, weekly, monthly"),
        ('run = "x"\nwhen = "daily at noon"', "cannot read time"),
        ('run = ""\nwhen = "daily at close"', "give the command"),
        ('run = "x"\nwhen = "daily at close"\ntimeout = "long"', r"\[refit\]"),
    ],
)
def test_mistakes(desk, refit, message):
    write(desk.root / "deployments" / "m.toml", f'model = "m.sco"\n[refit]\n{refit}\n')
    with pytest.raises(ConfigError, match=message):
        desk.deployment("m").build_model()


def test_it_needs_collected_data(desk):
    write(desk.root / "config.toml", "[storage]\ncollect = false\n")
    with pytest.raises(ConfigError, match="collect is off"):
        deploy(desk).build_model()


def test_schedules():
    def times(text, days=70):
        start = at("2024-05-20")
        return [
            f"{t:%m-%d %H:%M}"
            for t in refit_schedule(text, CAL).between(CAL, start, start + pd.Timedelta(days=days))
        ]

    assert times("monthly at close+2h") == ["05-31 22:00", "06-28 22:00"]
    assert times("weekly at 18:00", 12) == ["05-24 22:00", "05-31 22:00"]
    assert len(times("every 5 sessions at open-1h")) == 9
    with pytest.raises(ValueError):
        refit_schedule("every 0 sessions at close", CAL)


def test_a_round_of_the_daemon_trains(desk):
    deploy(desk)
    run("tick", "-w", desk.root)
    store = desk.store()
    store.set("m@paper", "refit", True)
    run("tick", "-w", desk.root)
    kept = [
        strata.from_bytes(store.load_fit("m@paper", v)).through for v, _ in store.fits("m@paper")
    ]
    assert kept[-1] == "2024-05-31" and kept[0] == str(
        CAL._hours.index[CAL._hours["close"].searchsorted(daemon.utcnow()) - 1].date()
    )
