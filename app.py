#!/usr/bin/env python3
"""Entry point for the graphical interface.

    python app.py

Requires a desktop session; on a headless machine use ``run_headless.py``.
"""

import sys


def main() -> int:
    try:
        import tkinter  # noqa: F401
    except ImportError:
        sys.stderr.write(
            "Tkinter is not available in this Python installation.\n"
            "On Debian/Ubuntu install it with:  sudo apt install python3-tk\n"
            "On Windows and macOS it ships with the python.org installer.\n"
            "To run without a graphical interface, use:  python run_headless.py --help\n")
        return 1

    from gui.app import main as run_gui
    run_gui()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
