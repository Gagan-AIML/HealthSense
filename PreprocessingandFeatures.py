"""
preprocessing_and_features.py
Preprocess disease CSVs and fetch weather (Open-Meteo) to generate
merged features for modelling.

Usage:
    python preprocessing_and_features.py

Requirements:
    pip install pandas requests tqdm geopy pycountry

Notes:
 - Place this script in HealthSense_Project/scripts/
 - Put raw csvs in HealthSense_Project/data/
 - Outputs will be saved to HealthSense_Project/outputs/
"""

import os
import time
import json
from datetime import datetime, timedelta
from collections import defaultdict

import pandas as pd
import numpy as np
import requests
from tqdm import tqdm

# Optional: geocoding state names to lat/lon. We'll use a minimal built-in mapping for reliability.
STATE_CENTROIDS = {
    "Jammu & Kashmir": (33.7782, 76.5762),
    "Jammu": (33.7782, 76.5762),
    "Delhi": (28.7041, 77.1025),
    "Maharashtra": (19.7515, 75.7139),
    "Karnataka": (15.3173, 75.7139),
    "Tamil Nadu": (11.1271, 78.6569),
    "West Bengal": (22.9868, 87.8550),
    "Assam": (26.2006, 92.9376),
    "Kerala": (10.8505, 76.2711),
    # Add more states as needed. Use the exact names that appear in your CSVs.
}

# Paths (adjust if needed)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # parent of scripts/
DATA_DIR = os.path.join(ROOT, "data")
OUTPUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DENGUE_FILE = os.path.join(DATA_DIR, "dengue_cases_in_india.csv")
FLU_FILE = os.path.join(DATA_DIR, "RS_249_AU2634_Annexure-II.csv")  # influenza from IDSP
OUTPUT_FEATURES = os.path.join(OUTPUT_DIR, "features_pan_india.csv")
MERGED_OUT = os.path.join(OUTPUT_DIR, "merged_timeseries.csv")

# ---------- Helper functions ----------

def safe_read_csv(path):
    """Read csv with common encodings & return DataFrame."""
    for enc in ["utf-8", "latin1", "iso-8859-1"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    raise RuntimeError(f"Failed to read CSV: {path}")

def normalize_state_name(s):
    """Simple normalize for state names (strip, title-case)."""
    if pd.isna(s):
        return s
    s = str(s).strip()
    # quick fixes
    s = s.replace(" & ", " & ").replace(" and ", " & ")
    return s

def ensure_month_year(df, date_col_candidates):
    """
    If dataset has a proper date column, return as datetime.
    If dataset is monthly (Month-Year), try to create a date column as first day of month.
    """
    for c in date_col_candidates:
        if c in df.columns:
            try:
                df['date'] = pd.to_datetime(df[c], errors='coerce', dayfirst=True)
                # if many nulls, continue
                if df['date'].notna().sum() > 0.5 * len(df):
                    return df
                else:
                    df.drop(columns=['date'], inplace=True, errors=True)
            except Exception:
                pass

    # Try common monthly columns
    # Many IDSP files have 'Month' or 'Year' columns or 'Month-Year' strings
    if 'Month' in df.columns and 'Year' in df.columns:
        df['date'] = pd.to_datetime(df['Year'].astype(str) + '-' + df['Month'].astype(str) + '-01', errors='coerce')
        return df
    # search for column names containing 'month' or 'year'
    for c in df.columns:
        if 'month' in c.lower() and 'year' in ' '.join(df.columns).lower():
            # fallback: attempt parse
            df['date'] = pd.to_datetime(df[c] + "-01", errors='coerce')
            return df
    # fallback: if there's a 'Month-Year' col
    for c in df.columns:
        if 'month' in c.lower() or 'year' in c.lower():
            try:
                df['date'] = pd.to_datetime(df[c].astype(str) + '-01', errors='coerce')
                return df
            except Exception:
                pass

    # last resort: try parsing any column that looks like a date
    for c in df.columns:
        parsed = pd.to_datetime(df[c], errors='coerce', dayfirst=True)
        if parsed.notna().sum() > 0.5 * len(df):
            df['date'] = parsed
            return df

    # if nothing works, create a synthetic monthly index
    df['date'] = pd.NaT
    return df

def get_state_centroid(state_name):
    """Return (lat, lon) for state name from built-in dict or None."""
    if state_name in STATE_CENTROIDS:
        return STATE_CENTROIDS[state_name]
    # try simple variations
    k = state_name.title().replace('Province', '').strip()
    return STATE_CENTROIDS.get(k)

def fetch_weather_open_meteo(lat, lon, start_date, end_date):
    """
    Fetch daily aggregated weather from Open-Meteo (no API key).
    Returns DataFrame with date, temp_mean, rain_sum, humidity_mean, windspeed_mean.
    Note: Open-Meteo hourly-> aggregate to daily.
    """
    base = "https://api.open-meteo.com/v1/era5"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "daily": "temperature_2m_mean,precipitation_sum,windspeed_10m_mean,shortwave_radiation_sum",
        "timezone": "UTC",
    }
    resp = requests.get(base, params=params, timeout=60)
    data = resp.json()
    if 'daily' not in data:
        raise RuntimeError(f"No 'daily' in response for {lat},{lon}: {data.get('reason', data)}")
    daily = data['daily']
    df = pd.DataFrame(daily)
    # rename columns
    df = df.rename(columns={
        'time': 'date',
        'temperature_2m_mean': 'temp_mean',
        'precipitation_sum': 'rain_sum',
        'windspeed_10m_mean': 'windspeed_mean',
        'shortwave_radiation_sum': 'solar_sum'
    })
    df['date'] = pd.to_datetime(df['date'])
    return df

# ---------- Main processing ----------

def main():
    print("Starting preprocessing and feature generation...")

    # 1) Read disease datasets
    print("Reading dengue dataset...")
    dengue_df = safe_read_csv(dengue_cases_in_india.csv)
    print("Reading influenza/IDSP dataset...")
    flu_df = safe_read_csv(RS_249_AU2634_Annexure-II.csv)

    # 2) Normalize and inspect key columns
    print("Normalizing state names and extracting date columns...")
    # Try to detect typical columns
    for df, name in [(dengue_df, "dengue"), (flu_df, "flu")]:
        df.columns = [c.strip() for c in df.columns]
        # find state-like column
        possible_state_cols = [c for c in df.columns if 'state' in c.lower() or 'region' in c.lower()]
        state_col = possible_state_cols[0] if possible_state_cols else None
        if state_col is None:
            print(f"Warning: could not find state/region column in {name} dataset. Columns: {df.columns.tolist()}")
        else:
            df['state'] = df[state_col].apply(normalize_state_name)

    # Convert dates / months to a usable 'date' column
    dengue_df = ensure_month_year(dengue_df, ['Date', 'date', 'Month', 'Month-Year'])
    flu_df = ensure_month_year(flu_df, ['Date', 'date', 'Month', 'Month-Year', 'Month-Year'])

    # Standardize column name for case counts: try to find a numeric 'cases' column
    def find_cases_column(df):
        for c in df.columns:
            if c.lower() in ['cases', 'case_count', 'no_of_cases', 'no. of cases', 'confirmed_cases']:
                return c
        # fallback: find any numeric column not date/state
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]) and c not in ['latitude', 'longitude']:
                return c
        return None

    dengue_cases_col = find_cases_column(dengue_df)
    flu_cases_col = find_cases_column(flu_df)
    if dengue_cases_col is None:
        raise RuntimeError("Could not find cases column in dengue dataset.")
    if flu_cases_col is None:
        print("Warning: could not find numeric cases column in influenza dataset; check file manually.")

    dengue_df = dengue_df.rename(columns={dengue_cases_col: 'cases_dengue'})
    flu_df = flu_df.rename(columns={flu_cases_col: 'cases_flu'} if flu_cases_col else {})

    # 3) Aggregate to monthly state-level counts (if not already)
    print("Aggregating disease counts to monthly state-level time series...")
    for df in [dengue_df, flu_df]:
        if 'date' not in df.columns:
            df['date'] = pd.NaT

    # for dengue: try state + month aggregation
    dengue_df['year_month'] = dengue_df['date'].dt.to_period('M')
    flu_df['year_month'] = flu_df['date'].dt.to_period('M')

    dengue_monthly = dengue_df.groupby(['state', 'year_month']).agg({'cases_dengue': 'sum'}).reset_index()
    dengue_monthly['date'] = dengue_monthly['year_month'].dt.to_timestamp()
    if 'cases_flu' in flu_df.columns:
        flu_monthly = flu_df.groupby(['state', 'year_month']).agg({'cases_flu': 'sum'}).reset_index()
        flu_monthly['date'] = flu_monthly['year_month'].dt.to_timestamp()
    else:
        flu_monthly = pd.DataFrame(columns=['state', 'date', 'cases_flu'])

    # 4) Create master list of state-month combinations we will fetch weather for
    states = sorted(set(dengue_monthly['state'].dropna().unique().tolist() + flu_monthly['state'].dropna().unique().tolist()))
    print(f"Found {len(states)} unique states in datasets.")

    # For each state, get centroid
    state_centroids = {}
    for s in states:
        coord = get_state_centroid(s)
        if coord is None:
            print(f"Missing centroid for state '{s}'. Please add to STATE_CENTROIDS or provide lat/lon mapping.")
        else:
            state_centroids[s] = coord

    # 5) Set date range to fetch weather (min to max date in combined datasets)
    min_date = min(dengue_monthly['date'].min(), flu_monthly['date'].min() if not flu_monthly.empty else dengue_monthly['date'].min())
    max_date = max(dengue_monthly['date'].max(), flu_monthly['date'].max() if not flu_monthly.empty else dengue_monthly['date'].max())
    if pd.isna(min_date) or pd.isna(max_date):
        raise RuntimeError("Date range could not be determined. Inspect your CSVs for date parsing issues.")
    start_date = min_date - pd.Timedelta(days=7)  # small buffer
    end_date = max_date + pd.Timedelta(days=7)

    print(f"Fetching weather for date range: {start_date.date()} to {end_date.date()}")

    # 6) For each state centroid, fetch weather using Open-Meteo ERA5 (free)
    weather_by_state = {}
    for state, (lat, lon) in tqdm(state_centroids.items(), desc="States"):
        try:
            dfw = fetch_weather_open_meteo(lat, lon, start_date, end_date)
            dfw['state'] = state
            weather_by_state[state] = dfw
            time.sleep(1)  # be polite
        except Exception as e:
            print(f"Warning: failed weather fetch for {state} ({lat},{lon}): {e}")

    # 7) Combine weather into monthly aggregations aligned with disease monthly date
    weather_monthly_list = []
    for state, wdf in weather_by_state.items():
        if wdf.empty:
            continue
        wdf['year_month'] = wdf['date'].dt.to_period('M')
        agg = wdf.groupby('year_month').agg({
            'temp_mean': 'mean',
            'rain_sum': 'sum',
            'windspeed_mean': 'mean',
            'solar_sum': 'sum'
        }).reset_index()
        agg['state'] = state
        agg['date'] = agg['year_month'].dt.to_timestamp()
        weather_monthly_list.append(agg)
    if not weather_monthly_list:
        raise RuntimeError("No weather data fetched. Check centroids and API availability.")
    weather_monthly = pd.concat(weather_monthly_list, ignore_index=True)

    # 8) Merge disease monthly with weather monthly
    print("Merging disease & weather data...")
    merged = pd.merge(dengue_monthly[['state','date','cases_dengue']],
                      weather_monthly[['state','date','temp_mean','rain_sum','windspeed_mean','solar_sum']],
                      on=['state','date'],
                      how='left')

    if not flu_monthly.empty:
        merged = pd.merge(merged,
                          flu_monthly[['state','date','cases_flu']],
                          on=['state','date'],
                          how='left')

    # 9) Feature engineering: season, lags, rolling windows
    print("Generating features (lags, rolling averages, season)...")
    merged['month'] = merged['date'].dt.month
    def get_season(m):
        if m in [12,1,2]:
            return 'winter'
        if m in [3,4,5]:
            return 'summer'
        if m in [6,7,8,9]:
            return 'monsoon'
        return 'post_monsoon'
    merged['season'] = merged['month'].apply(get_season)

    # sort
    merged = merged.sort_values(['state','date'])
    # lags for cases and weather
    for lag in [1,2,3]:
        merged[f'cases_dengue_lag_{lag}'] = merged.groupby('state')['cases_dengue'].shift(lag)
        merged[f'temp_mean_lag_{lag}'] = merged.groupby('state')['temp_mean'].shift(lag)
        merged[f'rain_sum_lag_{lag}'] = merged.groupby('state')['rain_sum'].shift(lag)

    # rolling means
    merged['rain_3m_avg'] = merged.groupby('state')['rain_sum'].rolling(window=3, min_periods=1).mean().reset_index(0,drop=True)
    merged['temp_3m_avg'] = merged.groupby('state')['temp_mean'].rolling(window=3, min_periods=1).mean().reset_index(0,drop=True)

    # target: next month dengue cases (shift -1)
    merged['cases_dengue_next_month'] = merged.groupby('state')['cases_dengue'].shift(-1)

    # drop rows with NaN target
    merged_final = merged.dropna(subset=['cases_dengue_next_month']).reset_index(drop=True)

    # Save outputs
    print(f"Saving merged dataset to {MERGED_OUT}")
    merged.to_csv(MERGED_OUT, index=False)
    print(f"Saving feature dataset to {OUTPUT_FEATURES}")
    merged_final.to_csv(OUTPUT_FEATURES, index=False)

    print("Preprocessing & feature generation complete.")

if __name__ == "__main__":
    main()
