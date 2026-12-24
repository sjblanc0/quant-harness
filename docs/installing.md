# Install it: for yourself, for a server, or in a folder

`strata` is one command for everything: it compiles models, installs them and runs the daemon. What
it works on depends on where you are and who you are:

| | You | The system, as root | A workspace |
|---|---|---|---|
| For | your own computer | a server | trying things out, or one project in one folder |
| Settings | `~/.config/strata/config.toml` | `/etc/strata/config.toml` | `config.toml` in the folder |
| Deployments | `~/.config/strata/deployments/` | `/etc/strata/deployments/` | `deployments/` |
| Models | `~/.config/strata/models/` | `/etc/strata/models/` | `models/` |
| Records and log | `~/.local/state/strata/` | `/var/lib/strata/` | `.strata/` |
| Set up with | `strata init` | `sudo strata init` | `strata new FOLDER` |

A command is about the current folder if that has `deployments/`, and otherwise about your own
files. For root it is always about the system's, wherever it is run. `-w FOLDER` names another one.
`strata status` starts by saying which it is.

`XDG_CONFIG_HOME` and `XDG_STATE_HOME` move your own folders, as for other programs.

## Install a model

```sh
strata compile day.toml --data trees=trees.txt --universe symbols.txt \
  --through 2024-06-28                 # or build it from Python: writes day-1.strata
strata install day-1.strata            # for yourself; with sudo, for everyone
strata models                          # what is installed, and from where
strata show day-1
strata uninstall day-1
```

The file goes to `models/day-1.strata`, under the name in the recipe or the one you give with
`--as`. A deployment then only needs that name:

```toml
# ~/.config/strata/deployments/day-1.toml
model = "day-1"
```

- It is looked for in the workspace, then among your own models, then among the system's. Yours
  hides a system one with the same name. The system's daemon only uses the system's.
- `install` checks the file first, and then puts it in place in one step. A running daemon never
  sees half a model.
- Installing a newer version replaces the file. Running deployments [pick it up](refitting.md) and
  keep the versions they ran, so `strata rollback` still works.
- Your own models can only be read by you. The system's can be read by every user of the computer.

To backtest further back than the last version, use a folder with
[a file for every version](strata-models.md#1-export-each-trained-version) instead.

## Settings

`config.toml` holds what deployments use unless their own file says otherwise. Everything in it is
optional:

```toml
[defaults]
calendar = "XNYS"
grace = "10m"
record = 200

[defaults.data]
use = "alpaca"
freq = "1m"

[defaults.limits]
max_gross = 1.0
max_drawdown = 0.25

[ui]
port = 8788
```

It also takes `cash`, `[defaults.broker]` and `[defaults.costs]`. The system's file is read first,
then yours, then the workspace's, and last the deployment itself; each one only replaces the settings
it names. A table that names another `use` starts from nothing, since its options belong to that
source. The system's daemon does not read anybody's own settings.

Shared limits are defaults, not a barrier: a deployment can set its own. `mode = "live"` cannot be a
default, so real money is always a decision about one deployment.

## On a server

This is for Linux with systemd, as root, from a copy of this repository. The daemon gets an account
of its own, which can write its records and nothing else.

```sh
python3 -m venv /opt/strata
/opt/strata/bin/pip install ./compile/python ./harness     # needs Rust, for the compiler
ln -s /opt/strata/bin/strata /usr/local/bin/strata

cp packaging/systemd/strata.sysusers /etc/sysusers.d/strata.conf
cp packaging/systemd/strata.service /etc/systemd/system/
systemd-sysusers
strata init

install -m 600 /dev/null /etc/strata/credentials.env       # then add ALPACA_PAPER_KEY=... and so on
strata install day-1.strata                                # and write deployments/day-1.toml
systemctl enable --now strata
```

| | |
|---|---|
| `sudo strata status`, `log NAME`, `halt NAME`, `resume NAME` | as anywhere else |
| `systemctl restart strata` | after a change to deployments or settings |
| `journalctl -u strata` | the daemon's log |
| `systemctl edit strata` | to change how it starts |

- `sudo strata ...` acts as the owner of `/var/lib/strata` for everything that touches records, so
  neither the records nor a model's code ever end up belonging to root.
- `credentials.env` only reaches the daemon. A backtest you start by hand needs the keys in its own
  environment.
- For real money, `systemctl edit strata` and add:

  ```ini
  [Service]
  ExecStart=
  ExecStart=/usr/local/bin/strata up --live -w /etc/strata
  ```

Without root, use [`packaging/systemd/user/strata.service`](../packaging/systemd/user/strata.service)
and `systemctl --user enable --now strata`. `loginctl enable-linger` keeps it running while you are
logged out. On a Mac there is no service file yet: use `strata up -d`.
