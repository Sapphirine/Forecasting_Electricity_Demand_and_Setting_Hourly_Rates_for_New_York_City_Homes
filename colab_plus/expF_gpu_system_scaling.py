"""Measure the citywide panel and tariff workloads on the attached GPU."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gpu_system_benchmark import main

if __name__ == "__main__":
    main(ROOT / "outputs/colab_plus/expF_gpu_system_scaling", ROOT / "data/gpu_partitions")
