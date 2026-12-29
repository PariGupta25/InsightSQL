"""
Application Entry Point.
Runs the FastAPI web application (HTML/CSS/JS frontend) with Uvicorn.
"""

import subprocess
import sys
from pathlib import Path


def main():
    project_root = Path(__file__).resolve().parent

    venv_python = project_root / ".venv" / "Scripts" / "python.exe"
    python_exe = str(venv_python) if venv_python.exists() else sys.executable

    print("=" * 60)
    print("  InsightSQL — Verified SQL Business Analytics")
    print("  Starting FastAPI + HTML/CSS/JS Application...")
    print("  Open: http://localhost:8000")
    print("=" * 60)

    cmd = [
        python_exe,
        "-m",
        "uvicorn",
        "app.server:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--reload",
    ]

    try:
        subprocess.run(cmd, check=True, cwd=str(project_root))
    except KeyboardInterrupt:
        print("\nApplication stopped by user.")
    except Exception as e:
        print(f"\nFailed to launch application: {e}")


if __name__ == "__main__":
    main()
