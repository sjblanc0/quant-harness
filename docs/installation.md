# Installation

## Requirements

- Python 3.11 or later
- [Rust](https://rustup.rs) 1.91 or later, to build the Strata compiler
- Linux or macOS

The packages are not yet published to PyPI. Install them from a clone of the repository:

```sh
git clone https://github.com/sjblanc0/strata-harness
cd strata-harness
```

## User installation

With [uv](https://docs.astral.sh/uv/):

```sh
uv tool install ./harness --with ./compile/python
```

With pip:

```sh
python3 -m venv ~/.local/share/strata
~/.local/share/strata/bin/pip install ./compile/python ./harness
ln -s ~/.local/share/strata/bin/strata ~/.local/bin/strata
```

The Strata compiler is optional. Without `./compile/python`, Python models work, but `.strata` files
cannot be compiled or run, and Rust is not required.

Create the user configuration in `~/.config/strata`:

```sh
strata init
```

To keep everything in a single directory instead, create a [workspace](getting-started.md) with
`strata new`.

### Running as a user service

On Linux with systemd:

```sh
mkdir -p ~/.config/systemd/user
cp packaging/systemd/user/strata.service ~/.config/systemd/user/
systemctl --user enable --now strata
loginctl enable-linger
```

`enable-linger` keeps the service running after you log out.

On macOS, no service definition is provided. Run the daemon in the background with `strata up -d`.

## System installation

These steps install strata-harness as a systemd service on Linux. Run them as root from the
repository root.

1. Install the program:

   ```sh
   python3 -m venv /opt/strata
   /opt/strata/bin/pip install ./compile/python ./harness
   ln -s /opt/strata/bin/strata /usr/local/bin/strata
   ```

2. Create the service account and install the unit:

   ```sh
   cp packaging/systemd/strata.sysusers /etc/sysusers.d/strata.conf
   cp packaging/systemd/strata.service /etc/systemd/system/
   systemd-sysusers
   strata init
   ```

3. Create the credentials file and add the [broker keys](configuration.md#environment-variables), one
   `NAME=value` per line:

   ```sh
   install -m 600 /dev/null /etc/strata/credentials.env
   ```

4. Install a model, and create a [deployment](configuration.md#deployment-files) in
   `/etc/strata/deployments/`:

   ```sh
   strata install day-1.strata
   ```

5. Start the service:

   ```sh
   systemctl enable --now strata
   ```

### Managing the service

| Command | Description |
|---|---|
| `sudo strata status` | Show the state of all deployments |
| `systemctl restart strata` | Apply changes to deployments or settings |
| `journalctl -u strata` | Show the daemon log |
| `systemctl edit strata` | Override unit settings |

### Permissions

The daemon runs as the `strata` user, which can write only to `/var/lib/strata`. When run as root,
commands that access records switch to the owner of that directory.

`credentials.env` is read by the service only. Commands run by hand, such as `strata backtest`, take
credentials from their own environment.

### Enabling live trading

Live trading requires the `--live` flag. Add it with `systemctl edit strata`:

```ini
[Service]
ExecStart=
ExecStart=/usr/local/bin/strata up --live -w /etc/strata
```

## See also

- [Configuration](configuration.md)
- [Operations](operations.md)
