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

Create the user configuration in `~/.strata`:

```sh
strata init
```

Settings, models and records are all kept there. For separate projects, create a
[workspace](getting-started.md) for each with `strata new`.

Start the daemon with `strata up -d`. See [Running continuously](operations.md#running-continuously)
for servers.

## System installation

A system installation is shared by all users. It keeps its configuration in `/etc/strata` and its
data in `/var/lib/strata`. Run these steps as root from the repository root.

1. Install the program:

   ```sh
   python3 -m venv /opt/strata
   /opt/strata/bin/pip install ./compile/python ./harness
   ln -s /opt/strata/bin/strata /usr/local/bin/strata
   ```

2. Create an account for the daemon, so that it does not run as root. On Linux:

   ```sh
   useradd --system --home-dir /var/lib/strata strata
   ```

3. Create the configuration:

   ```sh
   strata init
   ```

4. Install a model, and create a [deployment](configuration.md#deployment-files) in
   `/etc/strata/deployments/`:

   ```sh
   strata install day-1.strata
   ```

5. Start the daemon, with the [broker keys](configuration.md#environment-variables) in its environment:

   ```sh
   strata up -d
   ```

`strata init` gives `/var/lib/strata` to the `strata` account. When run as root, commands that access
data, including `strata up`, switch to the owner of that directory.

## See also

- [Configuration](configuration.md)
- [Operations](operations.md)
