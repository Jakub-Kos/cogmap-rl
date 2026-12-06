"""Their trainNet.py with the street world available as `--env LRoom-Streets-18x18-v0`. Takes the same options."""

import runpy
from pathlib import Path

import streets  # noqa: F401  (registers the world)

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent.parent / "third_party" / "pRNN" / "examples" / "trainNet.py"), run_name="__main__")
