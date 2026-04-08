"""Scoring calculator matching the hackathon competition rules.

Computes:
- Energy cost (electricity @ 0.11 €/kWh, gas @ 0.06 €/kWh)
- CO2 penalty (per zone, per hour above thresholds)
- Temperature penalty (per zone, per hour outside comfort bands)
"""

import numpy as np
import pandas as pd

ELEC_PRICE = 0.11  # €/kWh
GAS_PRICE = 0.06   # €/kWh
J_TO_KWH = 1.0 / 3_600_000.0

ZONE_NAMES = ["SPACE1-1", "SPACE2-1", "SPACE3-1", "SPACE4-1", "SPACE5-1"]

# --- S1/S2/S3 temperature limits (outdoor-temp-dependent) ---

def s1_lower(t_out_24h: float) -> float:
    if t_out_24h <= 0:
        return 20.5
    if t_out_24h >= 20:
        return 22.0
    return 20.5 + (22.0 - 20.5) * t_out_24h / 20.0

def s1_upper(t_out_24h: float) -> float:
    if t_out_24h <= 0:
        return 22.0
    if t_out_24h >= 15:
        return 25.0
    return 22.0 + (25.0 - 22.0) * t_out_24h / 15.0

def s2_lower(t_out_24h: float) -> float:
    if t_out_24h <= 0:
        return 20.5
    if t_out_24h >= 20:
        return 21.0
    return 20.5 + (21.0 - 20.5) * t_out_24h / 20.0

def s2_upper(t_out_24h: float) -> float:
    if t_out_24h <= 0:
        return 23.0
    if t_out_24h >= 15:
        return 26.0
    return 23.0 + (26.0 - 23.0) * t_out_24h / 15.0

def s3_lower(_: float) -> float:
    return 20.0

def s3_upper(t_out_24h: float) -> float:
    if t_out_24h <= 10:
        return 25.0
    return 27.0


def compute_scoring(csv_path: str) -> dict:
    """Compute full scoring breakdown from an eplusout.csv file."""
    df = pd.read_csv(csv_path)

    # Clean column names (strip whitespace)
    df.columns = df.columns.str.strip()

    # --- Energy ---
    elec_col = [c for c in df.columns if "Electricity:Facility" in c and "Net" not in c][0]
    gas_col = [c for c in df.columns if "NaturalGas:Facility" in c][0]

    total_elec_j = df[elec_col].sum()
    total_gas_j = df[gas_col].sum()

    total_elec_kwh = total_elec_j * J_TO_KWH
    total_gas_kwh = total_gas_j * J_TO_KWH

    energy_cost = total_elec_kwh * ELEC_PRICE + total_gas_kwh * GAS_PRICE

    # --- 24h rolling outdoor temp average ---
    outdoor_col = [c for c in df.columns if "Outdoor Air Drybulb Temperature" in c][0]
    outdoor_temp = df[outdoor_col].values
    # 24h rolling average (24 hourly rows)
    t_out_24h = pd.Series(outdoor_temp).rolling(window=24, min_periods=1).mean().values

    # --- CO2 penalty ---
    co2_penalty = 0.0
    zone_co2_details = {}
    for zone in ZONE_NAMES:
        co2_col = [c for c in df.columns if f"{zone} THERMAL ZONE:Zone Air CO2 Concentration" in c]
        if not co2_col:
            continue
        co2 = df[co2_col[0]].values
        hours_above_770 = np.sum(co2 > 770)
        hours_above_970 = np.sum(co2 > 970)
        hours_above_1220 = np.sum(co2 > 1220)

        penalty = 0.0
        for val in co2:
            if val > 1220:
                penalty += 50.0
            elif val > 970:
                penalty += 10.0
            elif val > 770:
                penalty += 2.0

        co2_penalty += penalty
        zone_co2_details[zone] = {
            "penalty_eur": round(penalty, 2),
            "hours_above_770": int(hours_above_770),
            "hours_above_970": int(hours_above_970),
            "hours_above_1220": int(hours_above_1220),
            "mean_ppm": round(float(np.mean(co2)), 1),
            "max_ppm": round(float(np.max(co2)), 1),
        }

    # --- Temperature penalty ---
    temp_penalty = 0.0
    zone_temp_details = {}
    for zone in ZONE_NAMES:
        temp_col = [c for c in df.columns if f"{zone} THERMAL ZONE:Zone Air Temperature" in c]
        if not temp_col:
            continue
        temps = df[temp_col[0]].values
        penalty = 0.0
        hours_outside_s1 = 0
        hours_outside_s2 = 0
        hours_outside_s3 = 0

        for i, t in enumerate(temps):
            t24 = t_out_24h[i]
            lo1, hi1 = s1_lower(t24), s1_upper(t24)
            lo2, hi2 = s2_lower(t24), s2_upper(t24)
            lo3, hi3 = s3_lower(t24), s3_upper(t24)

            if t < lo3 or t > hi3:
                penalty += 25.0
                hours_outside_s3 += 1
            elif t < lo2 or t > hi2:
                penalty += 5.0
                hours_outside_s2 += 1
            elif t < lo1 or t > hi1:
                penalty += 1.0
                hours_outside_s1 += 1

        temp_penalty += penalty
        zone_temp_details[zone] = {
            "penalty_eur": round(penalty, 2),
            "hours_outside_s1": int(hours_outside_s1),
            "hours_outside_s2": int(hours_outside_s2),
            "hours_outside_s3": int(hours_outside_s3),
            "mean_temp": round(float(np.mean(temps)), 2),
            "min_temp": round(float(np.min(temps)), 2),
            "max_temp": round(float(np.max(temps)), 2),
        }

    total_cost = energy_cost + co2_penalty + temp_penalty

    return {
        "total_cost_eur": round(total_cost, 2),
        "energy": {
            "electricity_kwh": round(total_elec_kwh, 1),
            "gas_kwh": round(total_gas_kwh, 1),
            "electricity_cost_eur": round(total_elec_kwh * ELEC_PRICE, 2),
            "gas_cost_eur": round(total_gas_kwh * GAS_PRICE, 2),
            "total_energy_cost_eur": round(energy_cost, 2),
        },
        "co2": {
            "total_penalty_eur": round(co2_penalty, 2),
            "zones": zone_co2_details,
        },
        "temperature": {
            "total_penalty_eur": round(temp_penalty, 2),
            "zones": zone_temp_details,
        },
    }


def get_timeseries(csv_path: str) -> dict:
    """Extract time-series data for charting."""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    outdoor_col = [c for c in df.columns if "Outdoor Air Drybulb Temperature" in c][0]
    elec_col = [c for c in df.columns if "Electricity:Facility" in c and "Net" not in c][0]
    gas_col = [c for c in df.columns if "NaturalGas:Facility" in c][0]

    result = {
        "timestamps": df["Date/Time"].tolist(),
        "outdoor_temp": df[outdoor_col].tolist(),
        "electricity_kwh": (df[elec_col] * J_TO_KWH).tolist(),
        "gas_kwh": (df[gas_col] * J_TO_KWH).tolist(),
        "zones": {},
    }

    for zone in ZONE_NAMES:
        temp_col = [c for c in df.columns if f"{zone} THERMAL ZONE:Zone Air Temperature" in c]
        co2_col = [c for c in df.columns if f"{zone} THERMAL ZONE:Zone Air CO2 Concentration" in c]
        zone_data = {}
        if temp_col:
            zone_data["temperature"] = df[temp_col[0]].tolist()
        if co2_col:
            zone_data["co2"] = df[co2_col[0]].tolist()
        result["zones"][zone] = zone_data

    return result


def get_monthly_energy(csv_path: str) -> dict:
    """Aggregate energy by month for bar charts."""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    elec_col = [c for c in df.columns if "Electricity:Facility" in c and "Net" not in c][0]
    gas_col = [c for c in df.columns if "NaturalGas:Facility" in c][0]

    # Parse month from Date/Time (format: " 01/01  01:00:00")
    df["month"] = df["Date/Time"].str.strip().str[:2].astype(int)

    monthly = df.groupby("month").agg({
        elec_col: "sum",
        gas_col: "sum",
    }).reset_index()

    return {
        "months": monthly["month"].tolist(),
        "electricity_kwh": (monthly[elec_col] * J_TO_KWH).round(1).tolist(),
        "gas_kwh": (monthly[gas_col] * J_TO_KWH).round(1).tolist(),
    }
