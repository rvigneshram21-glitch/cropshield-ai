#!/usr/bin/env python3
"""Master pipeline runner for CropShield AI ML edge training, TinyML export, and verification."""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.train import main as run_training
from scripts.export_edge_impulse_dataset import export_edge_impulse_csvs
from scripts.generate_c_model import generate_c_header
from scripts.validate_pipeline import main as run_validation

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 80)
    print("🌾 CROPSHIELD AI - COMPLETE END-TO-END PIPELINE RUNNER")
    print("=" * 80)

    # 1. Master Training & Model Comparison
    run_training()

    # 2. Export Clean Edge Impulse CSVs
    print("\n")
    export_edge_impulse_csvs()

    # 3. Export Standalone C++ TinyML Model Header
    print("\n")
    c_header_model = PROJECT_ROOT / "models" / "Optimized_EdgeAI_Farming_Dataset_10k_inferencing.h"
    c_header_firmware = PROJECT_ROOT / "firmware" / "CropShield_AI" / "Optimized_EdgeAI_Farming_Dataset_10k_inferencing.h"
    generate_c_header(c_header_model)
    generate_c_header(c_header_firmware)

    # 4. Validate Python vs Edge Impulse on Fixed Test Vectors
    print("\n")
    run_validation()

    print("\n" + "=" * 80)
    print("ALL INTEGRATION STAGES COMPLETED SUCCESSFULLY!")
    print("- Firmware: firmware/CropShield_AI/CropShield_AI.ino")
    print("- TinyML Header: firmware/CropShield_AI/Optimized_EdgeAI_Farming_Dataset_10k_inferencing.h")
    print("- Reports: reports/model_comparison_report.csv, reports/python_vs_edgeimpulse_validation.csv")
    print("Run `python src/test_manual.py --scenarios` for diagnostic CLI tests.")
    print("=" * 80)
