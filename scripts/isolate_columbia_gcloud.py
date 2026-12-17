"""Compatibility entry point for the project check. Never copies credentials."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gcp_project import PROJECT, REGION, verify_project


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    verify_project()
    print(f"Verified {PROJECT} for the Columbia workers in {REGION}.")
    print("The controllers select the authorized CLI account and project on each call.")


if __name__ == "__main__":
    main()
