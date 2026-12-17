"""Support the original file-path commands as well as the package entry points."""
from pathlib import Path
import sys


def direct_script_package():
    src_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(src_dir.parent))
    return src_dir.name
