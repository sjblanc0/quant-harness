# Editor support

Scripts have Python's syntax, so editors can treat `.strata` files as Python. The compiler generates a file
that describes the built-in names, for completion and help.

## VS Code

Associate the extension with Python in `.vscode/settings.json`:

```json
{
  "files.associations": { "*.strata": "python" }
}
```

Generate the built-in names in the root of the project, which Pylance and Pyright read:

```sh
strata stubs > __builtins__.pyi
```

Generate it again after updating Strata. The names are then also known in the Python files of the project.

### Problems from the compiler

This task in `.vscode/tasks.json` shows the problems of the open script in the editor. Start it with
*Tasks: Run Task*:

```json
{
  "version": "2.0.0",
  "tasks": [
    {
      "label": "strata check",
      "type": "shell",
      "command": "strata check ${relativeFile}",
      "presentation": { "reveal": "silent" },
      "problemMatcher": {
        "owner": "strata",
        "fileLocation": ["relative", "${workspaceFolder}"],
        "pattern": {
          "regexp": "^error: (.+?):(\\d+):(\\d+): (.*)$",
          "file": 1,
          "line": 2,
          "column": 3,
          "message": 4
        }
      }
    }
  ]
}
```

### Limitations

Only the compiler knows the rules of the language. Pylance and Pyright differ in these cases:

- A name in `previous(x)` that is defined further down is reported as undefined.
- With type checking turned on, which is not the default in Pylance, a fixed number where a type such as
  `Market[float]` is declared is reported as an error. Strata accepts it.
- Mistakes in types are mostly not reported.

## Other editors

Editors with a Python language server work in the same way. Set the file type of `*.strata` to Python and
generate `__builtins__.pyi`. For Vim:

```vim
autocmd BufRead,BufNewFile *.strata set filetype=python
```

## Formatting

[Ruff](https://docs.astral.sh/ruff/) formats scripts if it knows the extension:

```toml
# ruff.toml
extend-include = ["*.strata"]
extension = { strata = "python" }

[lint.per-file-ignores]
"*.strata" = ["F821"]  # built-in names
```

In `pyproject.toml`, these settings belong in `[tool.ruff]`.

## GitHub

This line in `.gitattributes` turns on highlighting:

```
*.strata linguist-language=Python
```
