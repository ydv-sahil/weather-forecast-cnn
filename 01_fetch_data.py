"""
01_fetch_data.py
================
STEP 1 of the project: download real weather data.

What this script does
---------------------
1. Calls the free Open-Meteo Historical Weather API (no API key needed).
2. Downloads 5 years (2021-01-01 to 2025-12-31) of DAILY weather for three cities:
      * Dataset A - Patiala, Punjab  (inland, subtropical)  -> used to TRAIN and TEST
      * Dataset B - Mumbai, Maharashtra (coastal, tropical) -> CROSS-DATASET validation (far climate)
      * Dataset C - New Delhi, Delhi (inland, semi-arid)    -> CROSS-DATASET validation (near climate)
3. Fills any missing values with simple linear interpolation.
4. Saves each city as a CSV file in the  data/  folder.

After this runs once, every other script works OFFLINE from the CSV files.

Run:   python 01_fetch_data.py
"""

import time
from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# Path(__file__).parent = the folder this script lives in. Using it means the
# script works no matter which folder you run it from.
PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"

API_URL = "https://archive-api.open-meteo.com/v1/archive"
START_DATE = "2021-01-01"
END_DATE = "2025-12-31"  # 5 full calendar years = 1826 days

# Latitude / longitude of the three cities.
CITIES = {
    "patiala": {"lat": 30.3398, "lon": 76.3869, "label": "Patiala, Punjab (Dataset A - inland)"},
    "mumbai": {"lat": 19.0760, "lon": 72.8777, "label": "Mumbai, Maharashtra (Dataset B - coastal)"},
    "delhi": {"lat": 28.6139, "lon": 77.2090, "label": "New Delhi, Delhi (Dataset C - inland)"},
}

# Open-Meteo variable name  ->  the short column name we use in the project.
DAILY_VARIABLES = {
    "temperature_2m_max": "temperature_max",   # maximum air temperature at 2 m  (deg C)
    "relative_humidity_2m_mean": "humidity",   # mean relative humidity          (%)
    "wind_speed_10m_max": "wind_speed",        # maximum wind speed at 10 m      (km/h)
    "surface_pressure_mean": "pressure",       # mean surface air pressure       (hPa)
    "precipitation_sum": "precipitation",      # total rain/snow in the day      (mm)
}


def download_city(lat, lon):
    """Ask the Open-Meteo API for daily weather at one location and return a DataFrame."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(DAILY_VARIABLES.keys()),  # comma-separated list of variables
        "timezone": "Asia/Kolkata",                # so each "day" is an Indian calendar day
    }

    # Try up to 3 times in case of a temporary network problem.
    for attempt in range(1, 4):
        try:
            response = requests.get(API_URL, params=params, timeout=60)
            response.raise_for_status()  # raises an error for HTTP 4xx / 5xx
            break
        except requests.RequestException as error:
            print(f"   attempt {attempt} failed: {error}")
            if attempt == 3:
                raise SystemExit("Could not download data. Check your internet connection and try again.")
            time.sleep(10)

    # The JSON looks like: {"daily": {"time": [...], "temperature_2m_max": [...], ...}}
    daily = response.json()["daily"]
    df = pd.DataFrame(daily)
    df = df.rename(columns={"time": "date", **DAILY_VARIABLES})
    df["date"] = pd.to_datetime(df["date"])
    return df


def clean(df):
    """Make sure there is exactly one row per day and no missing values."""
    df = df.set_index("date")

    # 1) Re-index to a complete daily calendar. If the API skipped a day,
    #    that day now appears as a row of NaN (missing) values.
    full_range = pd.date_range(START_DATE, END_DATE, freq="D")
    df = df.reindex(full_range)
    df.index.name = "date"

    # 2) Fill gaps with LINEAR INTERPOLATION: a missing day gets the value on
    #    the straight line between the day before and the day after.
    #    Weather changes smoothly from day to day, so this is a sensible, simple
    #    choice. limit_direction="both" also fills gaps at the very start/end.
    n_missing = int(df.isna().sum().sum())
    df = df.interpolate(method="linear", limit_direction="both")

    return df.reset_index(), n_missing


def main():
    DATA_DIR.mkdir(exist_ok=True)

    for name, info in CITIES.items():
        csv_path = DATA_DIR / f"{name}.csv"
        if csv_path.exists():
            print(f"[skip] {csv_path.name} already exists (delete it to download again).")
            continue

        print(f"Downloading {info['label']} ...")
        raw = download_city(info["lat"], info["lon"])
        df, n_missing = clean(raw)
        df.to_csv(csv_path, index=False, float_format="%.2f")

        print(f"   saved {csv_path.name}: {len(df)} days, "
              f"{df['date'].min().date()} to {df['date'].max().date()}, "
              f"{n_missing} missing values filled")
        time.sleep(2)  # be polite to the free API between requests

    # Show a quick preview so the student can see what the data looks like.
    print("\nPreview of data/patiala.csv:")
    print(pd.read_csv(DATA_DIR / "patiala.csv").head().to_string(index=False))
    print("\nDone. Data is ready in the data/ folder.")


if __name__ == "__main__":
    main()
