"""Module entrypoint enabling `python3 -m chimera`."""

from __future__ import annotations

from chimera.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
