"""What ``harness new`` writes."""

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
mode = "paper"              # "live" trades real money, and also needs `harness up --live`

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

IGNORE = """.harness/
.env
__pycache__/
"""

FILES = {
    "models/__init__.py": "",
    "models/example.py": MODEL,
    "deployments/example.toml": DEPLOYMENT,
    "deployments/minute.toml": MINUTE,
    ".gitignore": IGNORE,
}
