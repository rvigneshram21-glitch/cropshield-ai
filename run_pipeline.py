#!/usr/bin/env python3
"""Master pipeline runner for smart farming ML edge training and evaluation."""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.train import main as run_training

if __name__ == "__main__":
    print("=" * 80)
    print("EDGE AI + TINYML SMART FARMING ASSISTANT — COMPLETE PIPELINE RUNNER")
    print("=" * 80)
    run_training()
    print("\nPipeline execution completed successfully.")
    print("Run `python -m src.test_manual` to launch the interactive manual testing CLI.")
    print("Run `python -m unittest discover -s tests -v` to run automated scenario tests.")

