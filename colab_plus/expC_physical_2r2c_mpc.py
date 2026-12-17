"""Colab entry point for the causal thermal benchmark."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    from src.physical_thermal_mpc import main

    main(ROOT / "outputs/colab_plus/expC_physical_thermal")
