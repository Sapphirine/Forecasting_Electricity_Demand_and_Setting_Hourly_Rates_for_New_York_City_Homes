"""Run the shared evidence verifier on an attached Colab GPU."""

import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from src.evidence_verifier_benchmark import main as run_benchmark

    run_benchmark(root / "outputs/colab_plus/expE_llm_verifier")


if __name__ == "__main__":
    main()
