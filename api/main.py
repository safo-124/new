"""FastAPI backend for the HVAC hackathon dashboard.

Endpoints:
- GET  /api/models                  - List available simulation models
- GET  /api/scoring/{model}         - Full scoring breakdown
- GET  /api/timeseries/{model}      - Time-series data (sampled for charts)
- GET  /api/monthly/{model}         - Monthly energy aggregation
- GET  /api/compare                 - Side-by-side scoring for all models
"""

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.scoring import compute_scoring, get_timeseries, get_monthly_energy

app = FastAPI(title="HVAC Hackathon API")

# Allow Next.js dev server to call us
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Project root (one level up from api/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Map model names to their output directories
MODELS = {
    "rbc_full_on": PROJECT_ROOT / "rbc_full_on" / "eplus_out",
    "rbc_scheduled": PROJECT_ROOT / "rbc_scheduled" / "eplus_out",
}


def _get_csv_path(model: str) -> Path:
    if model not in MODELS:
        raise HTTPException(404, f"Model '{model}' not found. Available: {list(MODELS.keys())}")
    csv_path = MODELS[model] / "eplusout.csv"
    if not csv_path.exists():
        raise HTTPException(404, f"No simulation output for '{model}'. Run the simulation first.")
    return csv_path


@app.get("/api/models")
def list_models():
    """List available models and whether they have output data."""
    result = {}
    for name, out_dir in MODELS.items():
        csv_path = out_dir / "eplusout.csv"
        result[name] = {
            "has_data": csv_path.exists(),
            "output_dir": str(out_dir),
        }
    return result


@app.get("/api/scoring/{model}")
def get_scoring(model: str):
    """Full scoring breakdown for a model."""
    csv_path = _get_csv_path(model)
    return compute_scoring(str(csv_path))


@app.get("/api/monthly/{model}")
def get_monthly(model: str):
    """Monthly energy data for bar charts."""
    csv_path = _get_csv_path(model)
    return get_monthly_energy(str(csv_path))


@app.get("/api/timeseries/{model}")
def get_ts(model: str, start: int = 0, end: int = 168, step: int = 1):
    """Time-series data, sliced and optionally downsampled.

    Args:
        start: Start hour (default 0 = Jan 1 00:00)
        end: End hour (default 168 = first week)
        step: Take every Nth row (default 1 = hourly)
    """
    csv_path = _get_csv_path(model)
    data = get_timeseries(str(csv_path))

    # Slice and downsample all arrays
    sliced = {}
    for key, val in data.items():
        if isinstance(val, list):
            sliced[key] = val[start:end:step]
        elif isinstance(val, dict):
            sliced[key] = {}
            for zone_name, zone_data in val.items():
                sliced[key][zone_name] = {
                    k: v[start:end:step] if isinstance(v, list) else v
                    for k, v in zone_data.items()
                }
        else:
            sliced[key] = val

    return sliced


@app.get("/api/compare")
def compare_models():
    """Side-by-side scoring for all models that have data."""
    results = {}
    for name in MODELS:
        csv_path = MODELS[name] / "eplusout.csv"
        if csv_path.exists():
            results[name] = compute_scoring(str(csv_path))
    if not results:
        raise HTTPException(404, "No models have simulation output yet.")
    return results


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
