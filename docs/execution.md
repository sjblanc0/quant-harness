# Order execution

A model decides what to hold. The `[execution]` section of a deployment sets how the orders are placed.

```toml
[execution]
use = "limit"
offset = 5
wait = "15m"
then = "market"
```

To set a default for all deployments, use `[defaults.execution]` in [`config.toml`](configuration.md#defaults).

## Styles

| `use` | Description |
|---|---|
| `"market"` | Market orders, sent right after the decision. This is the default |
| `"limit"` | Limit orders, for a limited time |
| `"open"` | Market orders for the next opening auction |
| `"close"` | Market orders for the next closing auction |
| `"slices"` | Several market orders, spread over a period |

### `limit`

| Key | Default | Description |
|---|---|---|
| `offset` | `10` | How much worse than the price at the decision an order may fill, in basis points. A negative value asks for a better price |
| `wait` | `"30m"` | How long to wait for fills, or `"session"` to wait until the close |
| `then` | `"cancel"` | What to do with the rest: `"cancel"`, or `"market"` to trade it at market |

`wait` counts trading time. After the close, it starts at the next open. It never extends past the end of the
session. What is then sent at market fills at the next open.

### `open` and `close`

These take no settings. A decision after the close trades in the auction of the next session.

Alpaca does not accept orders for an auction shortly before it until 7 pm New York time. Orders are held until they
are accepted. Auctions do not take fractional shares, so `fractional = true` cannot be combined with these styles.

### `slices`

| Key | Default | Description |
|---|---|---|
| `over` | `"1h"` | Length of the period. It ends with the session at the latest |
| `every` | `"5m"` | Time between two orders |
| `max_share` | none | Maximum order size as a share of the volume traded in the preceding `every`, such as `0.05` |

What a slice does not fill is added to the next one. With `max_share`, a trade may remain incomplete at the end of the
period. The volume comes from `[data]`. The free Alpaca feed, `iex`, reports the volume of a single exchange.

## Rules

- **New targets replace open orders.** At each decision, open orders are cancelled first. If the broker does not confirm
  this within 10 seconds, the affected symbols are left out of the decision.
- **Switching sides takes two orders at Alpaca.** The order that closes a position has to fill before the one that opens
  the opposite side is sent. With `open`, the second is a market order. With `close`, it is not sent, and the next
  decision takes care of it.
- **Short positions are whole shares at Alpaca**, also with `fractional = true`.
- **Orders are never sent twice.** The harness records them before sending, with ids that the broker accepts only once.
  After a crash, it sends the missing ones if the decision is not older than `grace`.
- **Halting cancels open orders** and ends the execution.
- Trades that are not completely filled are listed in the [log](operations.md#event-results) next to the decision.

While orders are open, the daemon checks them every 10 seconds. Use the daemon rather than `strata tick` for
styles other than `market`.

## Results

```sh
strata orders day-1
```

```
 Time               Symbol   Kind     Shares   Decided at   Filled at   Shortfall   Status
 ─────────────────────────────────────────────────────────────────────────────────────────
 Thu Jun 27 15:30   AAA      limit       120        41.20       41.21        +2.4   filled
 Thu Jun 27 15:30   BBB      limit       -35       118.02      117.95        +5.9   filled

Average shortfall: +4.1 basis points
```

*Shortfall* compares the average fill price with the price at the decision. Positive values are a loss. Compare the
average with `bps` in [`[costs]`](configuration.md#costs) to check whether backtests assume realistic costs. The
dashboard shows the same under *Activity*.

## Cancel orders and close positions

```sh
strata cancel day-1     # cancel open orders; the deployment continues with its next decision
strata flatten day-1    # halt the deployment and close all positions at market
```

`strata flatten` asks for confirmation and closes every position in the account. Outside trading hours, the orders fill
at the next open. The deployment stays halted until `strata resume`.

Both work with and without the daemon. They do not need the model or its feeds. With a simulated broker, prices are
needed.

## Backtests

Backtests and simulated paper trading use the same style. Fills are derived from the bars of `[data]`:

| Order | Fills |
|---|---|
| Market | At the open of the next bar |
| Limit | At the open of a bar if it is at the limit or better. Otherwise at the limit, if the price goes beyond it |
| Opening auction | At the open of the first bar of the session |
| Closing auction | At the close of the last bar of the session |

All fills are complete and pay the costs set in `[costs]`. A real limit order can fill partially or not at all at the
same prices, so expect worse results.

Styles that depend on the time of day need shorter bars. `limit` with a `wait` other than `"session"`, and `slices`,
are refused with daily bars. `wait` and `every` have to be multiples of the bar length. To backtest such a deployment
with daily bars, choose another style:

```sh
strata backtest day-1 --execution market
```

## Other brokers

A [custom broker](extending.md#brokers) supports `market` by default. For the other styles, it has to declare the kinds
of orders that it accepts and report on their state.
