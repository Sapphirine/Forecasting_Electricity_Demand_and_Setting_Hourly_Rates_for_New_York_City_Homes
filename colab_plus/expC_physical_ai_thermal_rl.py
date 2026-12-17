"""Compatibility entry point for expC_physical_2r2c_mpc."""
from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("expC_physical_2r2c_mpc.py")), run_name="__main__")
