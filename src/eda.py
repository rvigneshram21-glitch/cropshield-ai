"""Exploratory Data Analysis (EDA) module for inspecting dataset and generating comprehensive HTML reports."""

import sys
from pathlib import Path
from typing import Any, Dict

# Ensure project root is in sys.path so module can be executed directly or imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.config import (
    CONDITION_TARGET,
    FEATURE_COLUMNS,
    ORIGINAL_DATA_PATH,
    PUMP_TARGET,
    REPORT_DIR,
)


def run_eda(data_path: Path = ORIGINAL_DATA_PATH) -> Dict[str, Any]:
    """Inspects the dataset and outputs summary metrics and an HTML report."""
    print("=" * 70)
    print(f"RUNNING EXPLORATORY DATA ANALYSIS ON: {data_path.name}")
    print("=" * 70)

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {data_path}")

    if str(data_path).endswith(".csv"):
        df = pd.read_csv(data_path)
    else:
        df = pd.read_excel(data_path)

    n_rows, n_cols = df.shape
    missing_counts = df.isnull().sum().to_dict()
    total_missing = sum(missing_counts.values())
    n_duplicates = int(df.duplicated().sum())

    crops = df["Crop_Type"].value_counts().to_dict()
    conditions = df[CONDITION_TARGET].value_counts().to_dict()
    pump_counts = df[PUMP_TARGET].value_counts().to_dict()

    cond_pump_crosstab = pd.crosstab(df[CONDITION_TARGET], df[PUMP_TARGET])
    cond_rain_pump = pd.crosstab([df[CONDITION_TARGET], df["Rain_Detected"]], df[PUMP_TARGET])

    num_cols = [c for c in FEATURE_COLUMNS if c != "Crop_Type"]
    stats_df = df[num_cols].describe().T[["min", "mean", "50%", "max", "std"]]

    # Build HTML Report
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    html_path = REPORT_DIR / "eda_report.html"

    crosstab_html = cond_pump_crosstab.to_html(classes="table table-bordered")
    rain_crosstab_html = cond_rain_pump.to_html(classes="table table-bordered")
    stats_html = stats_df.to_html(classes="table table-striped")

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Smart Farming ML — Comprehensive EDA Report</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; margin: 30px; background: #f8fafc; color: #1e293b; line-height: 1.5; }}
        h1, h2, h3 {{ color: #0f172a; margin-top: 0; }}
        .header {{ background: #166534; color: white; padding: 24px; border-radius: 8px; margin-bottom: 24px; }}
        .header h1 {{ color: white; margin-bottom: 8px; }}
        .card {{ background: white; border-radius: 8px; padding: 20px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
        table {{ border-collapse: collapse; width: 100%; margin-top: 12px; }}
        th, td {{ padding: 10px 14px; text-align: left; border: 1px solid #e2e8f0; font-size: 14px; }}
        th {{ background: #f1f5f9; font-weight: 600; }}
        .badge {{ display: inline-block; padding: 4px 10px; border-radius: 4px; font-weight: 600; font-size: 12px; }}
        .badge-success {{ background: #dcfce7; color: #166534; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 16px; }}
        .stat-box {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 16px; text-align: center; }}
        .stat-num {{ font-size: 28px; font-weight: 700; color: #166534; }}
        .stat-lbl {{ font-size: 13px; color: #64748b; margin-top: 4px; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🌾 Edge AI Smart Farming — Exploratory Data Analysis</h1>
        <p>Comprehensive inspection of base agricultural telemetry dataset (<code>{data_path.name}</code>)</p>
    </div>

    <div class="grid">
        <div class="stat-box">
            <div class="stat-num">{n_rows:,}</div>
            <div class="stat-lbl">Total Observations</div>
        </div>
        <div class="stat-box">
            <div class="stat-num">{n_cols}</div>
            <div class="stat-lbl">Sensor & Target Columns</div>
        </div>
        <div class="stat-box">
            <div class="stat-num">{len(crops)}</div>
            <div class="stat-lbl">Crops Represented</div>
        </div>
        <div class="stat-box">
            <div class="stat-num">{n_duplicates}</div>
            <div class="stat-lbl">Duplicate Rows</div>
        </div>
        <div class="stat-box">
            <div class="stat-num">{total_missing}</div>
            <div class="stat-lbl">Missing Values</div>
        </div>
    </div>

    <div class="card">
        <h2>Target Distribution: Condition_Label</h2>
        <table>
            <tr><th>Condition</th><th>Observations</th><th>Percentage</th></tr>
            {"".join(f"<tr><td><strong>{k}</strong></td><td>{v:,}</td><td>{v/n_rows*100:.2f}%</td></tr>" for k, v in conditions.items())}
        </table>
    </div>

    <div class="card">
        <h2>Target Distribution: Pump_Action</h2>
        <table>
            <tr><th>Pump State</th><th>Count</th><th>Percentage</th></tr>
            {"".join(f"<tr><td>{'Pump ON (1)' if k == 1 else 'Pump OFF (0)'}</td><td>{v:,}</td><td>{v/n_rows*100:.2f}%</td></tr>" for k, v in pump_counts.items())}
        </table>
    </div>

    <div class="card">
        <h2>Agronomic Cross-Tabulation: Condition vs Pump Action</h2>
        <p>Reveals the deterministic dependency between crop stress conditions and irrigation activation:</p>
        {crosstab_html}
    </div>

    <div class="card">
        <h2>Rain Sensor Interaction with Pump Control</h2>
        <p>Cross-tabulation showing how <code>Rain_Detected</code> overrides pump activation during stress conditions:</p>
        {rain_crosstab_html}
    </div>

    <div class="card">
        <h2>Numerical Sensor Distribution (Min, Mean, Median, Max, Std)</h2>
        {stats_html}
    </div>

    <div class="card">
        <h2>Crop Representation</h2>
        <table>
            <tr><th>Crop Type</th><th>Samples</th><th>Crop Type</th><th>Samples</th></tr>
            {"".join(f"<tr><td>{list(crops.keys())[i]}</td><td>{list(crops.values())[i]}</td><td>{list(crops.keys())[i+1] if i+1 < len(crops) else ''}</td><td>{list(crops.values())[i+1] if i+1 < len(crops) else ''}</td></tr>" for i in range(0, len(crops), 2))}
        </table>
    </div>
</body>
</html>
"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"EDA report generated successfully at: {html_path}")

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "crops": crops,
        "conditions": conditions,
        "pump_counts": pump_counts,
        "report_path": str(html_path),
    }


if __name__ == "__main__":
    run_eda()
