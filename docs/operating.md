# Run it for real

## An Alpaca paper account

```sh
export ALPACA_PAPER_KEY=... ALPACA_PAPER_SECRET=...
```

```toml
symbols = ["SPY", "TLT"]

[data]
use = "alpaca"
freq = "1D"

[broker]
use = "alpaca"
```

Use a new, empty account: the harness refuses to trade beside positions it does not know. Keep keys
in the environment, never in a file you commit. The daemon reads them when it starts.

## Live

Set `mode = "live"`, export `ALPACA_LIVE_KEY` and `ALPACA_LIVE_SECRET`, and run
`harness up -d --live`. Without the flag nothing starts. Set `[limits]` first. Paper and live
records are kept apart, so the paper history stays.

## Stopping

| | |
|---|---|
| `harness halt NAME` | one deployment stops trading; its open orders are cancelled |
| `harness down` | the daemon stops; orders already sent stay with the broker |

Neither sells anything. To close positions, use the broker's own page while the deployment is
halted.

## Keeping it running

The computer has to be awake at decision time. On a server, let the system restart the daemon. For
systemd:

```ini
[Service]
WorkingDirectory=/srv/my-desk
EnvironmentFile=/etc/my-desk.env
ExecStart=/usr/local/bin/harness up
Restart=on-failure
[Install]
WantedBy=multi-user.target
```

Or run `harness tick` from cron every few minutes instead of the daemon. It does whatever is due and
exits. Keep the interval shorter than `grace`.

The web page only answers the computer it runs on. To see a server's page, use
`ssh -L 8788:127.0.0.1:8788 server`.

Changes to models and settings take effect after `harness down` and `harness up -d`.

## Why did it trade that?

For a compiled model, the harness keeps what each live or paper decision saw, together with the
exact version that made it. Run one again:

```sh
harness replay day-1                              # the newest: weights and what led to them
harness replay day-1 --at "2024-06-28 15:30"      # the last one up to then, in exchange time
harness replay day-1 --symbol AAA                 # the value of every layer for one symbol
harness replay day-1 --csv decision.csv           # everything, for a notebook
harness replay day-1 --all                        # check that every one comes out the same
```

It needs neither the feeds nor the model's file, and it trades nothing. The newest 200 decisions are
kept. Set `record = 1000` at the top of the deployment for more, or `record = 0` for none. They are
in `.harness/harness.db`, and their size depends on the number of symbols and how far back the model
looks.

## When something looks wrong

Start with `harness log NAME`, then `.harness/daemon.log`.

| Result | Meaning |
|---|---|
| `done`, `held` | it ran; `held` means the model chose to do nothing |
| `missed` | the harness was not running in time, so it did not trade late; or no model is fitted yet |
| `failed` | the model raised an error, or its data never came |
| `rejected` | the weights broke a limit |
| `interrupted` | the process died mid-decision; check the broker for orders already sent |
| `halted` | a limit or `harness halt` stopped it; `harness resume NAME` continues |
| `skipped` | an older refit made pointless by a newer one |
