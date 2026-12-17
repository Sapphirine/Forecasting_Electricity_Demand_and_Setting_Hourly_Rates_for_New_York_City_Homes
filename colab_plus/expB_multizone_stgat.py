"""Run the same timestamp-guarded NYISO validation and ablation study on Colab."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    from src.multizone_nyiso import main

    main(ROOT / "outputs/colab_plus/expB_multizone_stgnn")
