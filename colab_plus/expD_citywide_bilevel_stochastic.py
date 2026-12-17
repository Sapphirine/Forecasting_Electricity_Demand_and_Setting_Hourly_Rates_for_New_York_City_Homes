"""Compatibility entry point for the two-stage citywide retail study."""
import runpy
from pathlib import Path


if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).with_name('expD_citywide_12854_bilevel.py')), run_name='__main__')
