"""What ``harness new`` writes."""

MODEL = '''"""An example: hold whatever is above its own average. Replace it with your own."""

from dataclasses import dataclass

from quant_harness import Model, daily


@dataclass
class AboveAverage(Model):
    days: int = 100

    when = daily(at="close+5m")

    def decide(self, ctx):
        close = ctx.history("close", self.days)
        above = close.iloc[-1] > close.mean()
        return above / len(above)  # an equal share each, or cash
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

IGNORE = """.harness/
.env
__pycache__/
"""

FILES = {
    "models/__init__.py": "",
    "models/example.py": MODEL,
    "deployments/example.toml": DEPLOYMENT,
    ".gitignore": IGNORE,
}
