"""The smallest useful model: equal weights, put back in line every month."""

from strata_harness import Model, monthly


class EqualWeight(Model):
    when = monthly(at="close+5m")
    window = "30D"

    def decide(self, ctx):
        return {symbol: 1 / len(ctx.symbols) for symbol in ctx.symbols}
