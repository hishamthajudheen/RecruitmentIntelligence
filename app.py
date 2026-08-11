"""
Root entry point.

Usage:
  # Start FastAPI backend
  python app.py api

  # Start FastAPI in dev mode (auto-reload)
  python app.py api --reload

  # Start Streamlit frontend
  python app.py ui

  # Run both simultaneously
  python app.py both
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Venv resolution — always use the project's .venv regardless of which
# Python binary the user invoked app.py with.
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).parent.resolve()


def _venv_python() -> str:
    """Return the absolute path to the venv Python interpreter."""
    for rel in [".venv/Scripts/python.exe", ".venv/bin/python", ".venv/bin/python3"]:
        p = _PROJECT_ROOT / rel
        if p.exists():
            return str(p)
    raise RuntimeError(
        "Could not find .venv Python. Run 'uv sync' first."
    )


def _venv_bin(name: str) -> str:
    """Return the path to a venv script/binary, falling back to PATH lookup."""
    scripts = (_PROJECT_ROOT / ".venv" / "Scripts")
    if not scripts.exists():
        scripts = _PROJECT_ROOT / ".venv" / "bin"
    for candidate in [name, f"{name}.exe", f"{name}.EXE"]:
        p = scripts / candidate
        if p.exists():
            return str(p)
    return name  # fall back to PATH


def start_api(reload: bool = False) -> subprocess.Popen:
    # Always invoke the venv Python explicitly so the worker process
    # inherits the venv's site-packages — not whichever Python is on PATH.
    cmd = [
        _venv_python(), "-m", "uvicorn", "api.main:app",
        "--host", "127.0.0.1", "--port", "8000",
    ]
    if reload:
        cmd.append("--reload")
    return subprocess.Popen(cmd, cwd=str(_PROJECT_ROOT))


def start_ui() -> subprocess.Popen:
    return subprocess.Popen(
        [_venv_bin("streamlit"), "run", "streamlit/app.py",
         "--server.address", "127.0.0.1", "--server.port", "8501"],
        cwd=str(_PROJECT_ROOT),
    )


def main() -> None:
    args = sys.argv[1:]
    mode = args[0] if args else "ui"
    reload = "--reload" in args

    if mode == "api":
        print("Starting FastAPI server on http://127.0.0.1:8000 ...")
        if reload:
            print("  (reload mode — using venv Python for worker process)")
        p = start_api(reload=reload)
        p.wait()

    elif mode == "ui":
        print("Starting Streamlit on http://127.0.0.1:8501 ...")
        p = start_ui()
        p.wait()

    elif mode == "both":
        print("Starting both services...")
        api_proc = start_api()
        ui_proc = start_ui()
        try:
            ui_proc.wait()
        finally:
            api_proc.terminate()
            ui_proc.terminate()
    else:
        print(f"Unknown mode: {mode}. Use: api | ui | both")
        sys.exit(1)


if __name__ == "__main__":
    main()
