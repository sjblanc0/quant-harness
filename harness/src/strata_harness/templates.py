"""What ``strata new`` writes."""

MODEL = '''"""An example: hold whatever is above its own average. Replace it with your own."""

from dataclasses import dataclass

from strata_harness import Model, daily, intraday


@dataclass
class AboveAverage(Model):
    days: int = 100

    when = daily(at="close+5m")

    def decide(self, ctx):
        close = ctx.history("close", self.days)
        above = close.iloc[-1] > close.mean()
        return above / len(above)  # an equal share each, or cash


class EveryMinute(AboveAverage):
    """The same rule around the clock, so there is something to watch right away."""

    when = intraday("1m")
    window = "1D"
'''

DEPLOYMENT = """model = "models.example:AboveAverage"
symbols = ["AAA", "BBB", "CCC", "DDD"]
mode = "paper"              # "live" trades real money, and also needs `strata up --live`

[params]
days = 100

[data]
use = "synthetic"           # made-up prices; use "parquet", "alpaca" or your own source

[costs]
bps = 5

[limits]
max_gross = 1.0
max_drawdown = 0.25         # halt if equity falls this far from its peak
"""

MINUTE = """# Trades every minute, day and night, on made-up prices, for trying things out.
model = "models.example:EveryMinute"
symbols = ["AAA", "BBB", "CCC"]
calendar = "24/7"

[params]
days = 10                   # bars, here

[data]
use = "synthetic"
freq = "1m"
"""

IGNORE = """.strata/
.env
__pycache__/
"""

SETTINGS = """# Settings for everything here. Remove a "#" to set one, then restart the daemon.
# Reference: https://github.com/sjblanc0/strata-harness/blob/main/docs/configuration.md

# What a deployment uses unless its own file says otherwise.
[defaults]
# calendar = "XNYS"
# grace = "10m"             # a decision later than this is skipped, not traded
# cash = 100_000            # starting cash of the simulated broker
# record = 200              # decisions to keep for `strata replay`

[defaults.data]
# use = "alpaca"
# freq = "1m"

[defaults.broker]
# use = "alpaca"

[defaults.costs]
# bps = 5

[defaults.limits]
# max_gross = 1.0
# max_drawdown = 0.25

[defaults.execution]
# use = "market"  # or "limit", "open", "close" or "slices"

# Data that the daemon collects from the feeds of .strata models, for training and backtests.
[storage]
# collect = true
# limit = "10GB"            # the oldest data goes when there is more
# every = "session"         # or "15m", for feeds that only know the present
# path = "/mnt/disk/strata" # another place for it, and for backtests
# backtests = 200           # how many to keep

# Tells you when something needs attention. `strata notify` sends a test.
# [notify.desktop]
# use = "desktop"           # macOS or Linux; or "module:Name" for one of your own
# on = ["failed", "halted", "orders", "trouble"]

# The dashboard, which the daemon serves on this computer only.
[ui]
# enabled = true
# port = 8788
# title = "My desk"         # the name of the workspace by default
# theme = "auto"            # or "light" or "dark"
# timezone = "local"        # that of the browser, or a name such as "America/New_York"
# refresh = 5               # seconds
# rank_by = "sharpe"
# top = 20                  # deployments in the overview chart
"""

FILES = {
    "models/__init__.py": "",
    "models/example.py": MODEL,
    "deployments/example.toml": DEPLOYMENT,
    "deployments/minute.toml": MINUTE,
    "config.toml": SETTINGS,
    ".gitignore": IGNORE,
}
