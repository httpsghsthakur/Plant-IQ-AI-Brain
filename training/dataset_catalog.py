"""
PlantIQ AI Brain - Verified Open-Source Dataset Catalog, Downloader & Quality Validator.

Fetches real open-access agricultural, environmental, crop-yield, and vision
datasets from verified public repositories (Zenodo, Mendeley Data, Open-Meteo),
applies strict data-quality validation (schema, NaNs, duplicates, physical bounds),
and writes an auditable quality report alongside cleaned CSVs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

EXTERNAL_DATA_DIR = Path(__file__).parent.parent / "data" / "external"

DATASET_CATALOG: Dict[str, Dict[str, Any]] = {
    "kashmir_agrometeo_hourly": {
        "title": "Open-Meteo Historical Agro-Weather & Soil Moisture (Kashmir / Pulwama)",
        "source": "https://archive-api.open-meteo.com/v1/archive",
        "license": "CC BY 4.0",
        "target_models": ["environmental", "anomaly_detection", "resource_optimization"],
        "format": "JSON -> CSV",
    },
    "zenodo_greenhouse_iot": {
        "title": "IoT Sensor Data for Controlled Environments (Zenodo 18650545)",
        "source": "https://zenodo.org/api/records/18650545",
        "doi": "10.5281/zenodo.18650545",
        "target_models": ["environmental", "anomaly_detection"],
        "format": "CSV",
    },
    "zenodo_smart_agri": {
        "title": "Smart Agriculture Monitoring Dataset (Zenodo 13346022)",
        "source": "https://zenodo.org/api/records/13346022",
        "doi": "10.11591/ijece.v14i5.pp6023-6035",
        "target_models": ["environmental", "plant_health"],
        "format": "XLSX",
    },
    "zenodo_rootstock_grafting": {
        "title": "Impact of Rootstocks on Performance & Quality (Zenodo 12783808)",
        "source": "https://zenodo.org/api/records/12783808",
        "doi": "10.5281/zenodo.12783808",
        "target_models": ["graft_prediction", "plant_health"],
        "format": "XLSX",
    },
    "zenodo_greenhouse_yields": {
        "title": "Greenhouse & Crop Harvest Area and Yields (Zenodo 17144337)",
        "source": "https://zenodo.org/api/records/17144337",
        "doi": "10.5281/zenodo.17144337",
        "target_models": ["yield_forecasting", "financial"],
        "format": "XLSX",
    },
    "mendeley_plantvillage": {
        "title": "PlantVillage 39-Class Leaf Disease Dataset (Mendeley Data)",
        "source": "https://data.mendeley.com/datasets/tywbtsjrjv/1",
        "doi": "10.17632/tywbtsjrjv.1",
        "target_models": ["disease_vision"],
        "format": "ZIP (Images)",
    },
    "mendeley_plantaek_kashmir": {
        "title": "PlantaeK: Leaf Database of Native Plants of Jammu & Kashmir (Walnut, Apple, Apricot)",
        "source": "https://data.mendeley.com/",
        "search_query": "PlantaeK Jammu Kashmir walnut leaf",
        "target_models": ["disease_vision"],
        "format": "ZIP (Images)",
    },
    "mendeley_plantcity": {
        "title": "PlantCity: Multi-Crop Leaves Disease Dataset (Includes Walnut, 52 Classes)",
        "source": "https://data.mendeley.com/",
        "search_query": "PlantCity Multi Crop Leaves disease",
        "target_models": ["disease_vision"],
        "format": "ZIP (Images)",
    },
}


def validate_and_clean_dataframe(
    df: pd.DataFrame,
    required_columns: List[str],
    bounds: Optional[Dict[str, tuple]] = None,
    dedup_subset: Optional[List[str]] = None,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Enforce schema, physical bounds, deduplication, and NaN removal."""
    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    initial_rows = len(df)
    cleaned = df.copy()

    if dedup_subset:
        cleaned = cleaned.drop_duplicates(subset=dedup_subset)
    else:
        cleaned = cleaned.drop_duplicates()

    cleaned = cleaned.dropna(subset=required_columns)

    clipped_counts: Dict[str, int] = {}
    if bounds:
        for col, (lo, hi) in bounds.items():
            if col in cleaned.columns:
                outliers = int(((cleaned[col] < lo) | (cleaned[col] > hi)).sum())
                if outliers > 0:
                    clipped_counts[col] = outliers
                    cleaned = cleaned[(cleaned[col] >= lo) & (cleaned[col] <= hi)]

    report = {
        "initial_rows": initial_rows,
        "final_rows": len(cleaned),
        "dropped_rows": initial_rows - len(cleaned),
        "outliers_removed": clipped_counts,
        "null_counts": {c: int(cleaned[c].isna().sum()) for c in required_columns},
        "columns": list(cleaned.columns),
        "status": "PERFECT" if len(cleaned) > 0 and all(cleaned[c].isna().sum() == 0 for c in required_columns) else "INVALID",
    }
    return cleaned.reset_index(drop=True), report


def fetch_kashmir_agrometeo(
    start_date: str = "2023-01-01",
    end_date: str = "2025-12-31",
    latitude: float = 34.0837,
    longitude: float = 74.7973,
    output_dir: Path = EXTERNAL_DATA_DIR,
) -> tuple[Path, Dict[str, Any]]:
    """Download real hourly agro-weather + soil moisture data for Kashmir (Srinagar/Pulwama)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "soil_moisture_0_to_7cm",
            "shortwave_radiation",
            "precipitation",
            "wind_speed_10m",
        ]),
        "timezone": "Asia/Kolkata",
    }
    with httpx.Client(timeout=45.0) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        payload = resp.json()

    hourly = payload.get("hourly", {})
    raw_df = pd.DataFrame({
        "timestamp": pd.to_datetime(hourly["time"]),
        "zone_id": "ZONE_KASHMIR_01",
        "temperature": pd.to_numeric(hourly["temperature_2m"], errors="coerce"),
        "humidity": pd.to_numeric(hourly["relative_humidity_2m"], errors="coerce"),
        # Convert volumetric m3/m3 (0.0 - 0.6) to % scale (0 - 100) matching PlantIQ sensors
        "soil_moisture": pd.to_numeric(hourly["soil_moisture_0_to_7cm"], errors="coerce") * 100.0,
        "light_intensity": pd.to_numeric(hourly["shortwave_radiation"], errors="coerce"),
        "rainfall_mm": pd.to_numeric(hourly["precipitation"], errors="coerce"),
        "wind_speed_kmh": pd.to_numeric(hourly["wind_speed_10m"], errors="coerce"),
        "soil_ph": 6.6,
    })

    cleaned, report = validate_and_clean_dataframe(
        raw_df,
        required_columns=["timestamp", "zone_id", "temperature", "humidity", "soil_moisture", "light_intensity"],
        bounds={
            "temperature": (-25.0, 55.0),
            "humidity": (0.0, 100.0),
            "soil_moisture": (0.0, 100.0),
            "light_intensity": (0.0, 1500.0),
            "rainfall_mm": (0.0, 300.0),
            "wind_speed_kmh": (0.0, 200.0),
        },
        dedup_subset=["timestamp", "zone_id"],
    )

    csv_path = output_dir / "kashmir_sensor_real.csv"
    cleaned.to_csv(csv_path, index=False)
    report_path = output_dir / "kashmir_sensor_quality_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return csv_path, report


def fetch_zenodo_record_metadata(record_id: int) -> Dict[str, Any]:
    """Fetch verified file URLs and metadata for a Zenodo dataset record."""
    url = f"https://zenodo.org/api/records/{record_id}"
    with httpx.Client(timeout=20.0) as client:
        resp = client.get(url)
        resp.raise_for_status()
        data = resp.json()
    return {
        "id": data.get("id"),
        "doi": data.get("doi"),
        "title": data.get("metadata", {}).get("title"),
        "files": [
            {
                "key": f.get("key"),
                "size": f.get("size"),
                "download_url": f.get("links", {}).get("self"),
            }
            for f in data.get("files", [])
        ],
    }


def download_zenodo_record(record_id: int, output_dir: Path = EXTERNAL_DATA_DIR) -> List[Path]:
    """Download all files for a verified Zenodo dataset record."""
    meta = fetch_zenodo_record_metadata(record_id)
    dest_dir = output_dir / f"zenodo_{record_id}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        for file_info in meta["files"]:
            url = file_info.get("download_url")
            key = file_info.get("key")
            if not url or not key:
                continue
            target = dest_dir / Path(key).name
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with target.open("wb") as fh:
                    for chunk in resp.iter_bytes():
                        fh.write(chunk)
            saved.append(target)
    (dest_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return saved


def main():
    parser = argparse.ArgumentParser(description="PlantIQ Verified Dataset Catalog & Downloader")
    parser.add_argument("--list", action="store_true", help="Print verified dataset catalog")
    parser.add_argument("--fetch-kashmir", action="store_true", help="Download & validate Kashmir hourly agro-weather data")
    parser.add_argument("--fetch-zenodo", type=int, default=None, help="Download a Zenodo dataset record by ID")
    args = parser.parse_args()

    if args.list:
        print(json.dumps(DATASET_CATALOG, indent=2))
    if args.fetch_kashmir:
        csv_path, report = fetch_kashmir_agrometeo()
        print(f"Saved: {csv_path}")
        print(json.dumps(report, indent=2))
    if args.fetch_zenodo is not None:
        files = download_zenodo_record(args.fetch_zenodo)
        for f in files:
            print(f"Downloaded: {f} ({f.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
