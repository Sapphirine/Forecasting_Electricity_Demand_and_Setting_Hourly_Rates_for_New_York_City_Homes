"""Compatibility entry point for expB_multizone_stgat."""
from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("expB_multizone_stgat.py")), run_name="__main__")
