"""Analyze rbc_scheduled temperature and CO2 penalties in detail."""
import pandas as pd
import numpy as np

df = pd.read_csv("rbc_scheduled/eplus_out/eplusout.csv")
df.columns = df.columns.str.strip()

out_col = [c for c in df.columns if "Outdoor Air Drybulb Temperature" in c][0]
outdoor = df[out_col].values
t_out_24h = pd.Series(outdoor).rolling(24, min_periods=1).mean().values

def s1_lo(t):
    if t <= 0: return 20.5
    if t >= 20: return 22.0
    return 20.5 + (22.0 - 20.5) * t / 20.0

def s1_hi(t):
    if t <= 0: return 22.0
    if t >= 15: return 25.0
    return 22.0 + (25.0 - 22.0) * t / 15.0

zones = ["SPACE1-1", "SPACE2-1", "SPACE3-1", "SPACE4-1", "SPACE5-1"]

print("=== TEMPERATURE PENALTY ANALYSIS ===\n")
for z in zones:
    tcol = [c for c in df.columns if f"{z} THERMAL ZONE:Zone Air Temperature" in c][0]
    temps = df[tcol].values
    too_cold = 0
    too_hot = 0
    cold_months = np.zeros(12)
    hot_months = np.zeros(12)
    cold_gaps = []
    hot_gaps = []
    cold_outdoor = []
    hot_outdoor = []

    for i in range(len(temps)):
        lo = s1_lo(t_out_24h[i])
        hi = s1_hi(t_out_24h[i])
        month = min(i // 730, 11)
        if temps[i] < lo:
            too_cold += 1
            cold_months[month] += 1
            cold_gaps.append(lo - temps[i])
            cold_outdoor.append(outdoor[i])
        elif temps[i] > hi:
            too_hot += 1
            hot_months[month] += 1
            hot_gaps.append(temps[i] - hi)
            hot_outdoor.append(outdoor[i])

    print(f"{z}: too_cold={too_cold}h, too_hot={too_hot}h")
    cm = " ".join(f"M{m+1}:{int(cold_months[m])}" for m in range(12) if cold_months[m] > 0)
    hm = " ".join(f"M{m+1}:{int(hot_months[m])}" for m in range(12) if hot_months[m] > 0)
    if cm:
        print(f"  Cold months: {cm}")
        print(f"  Cold gap: avg={np.mean(cold_gaps):.2f}C, max={np.max(cold_gaps):.2f}C")
        print(f"  Outdoor when cold: avg={np.mean(cold_outdoor):.1f}C")
    if hm:
        print(f"  Hot months: {hm}")
        print(f"  Hot gap: avg={np.mean(hot_gaps):.2f}C, max={np.max(hot_gaps):.2f}C")
        print(f"  Outdoor when hot: avg={np.mean(hot_outdoor):.1f}C")
    print()

# RBC setpoint analysis during violations
print("=== RBC HEATING SETPOINT vs S1 LIMIT ===\n")
htg_col = [c for c in df.columns if "HTG-SETP-SCH:Schedule Value" in c]
clg_col = [c for c in df.columns if "CLG-SETP-SCH:Schedule Value" in c]
if htg_col:
    htg = df[htg_col[0]].values
    print(f"Heating SP: min={htg.min():.1f}, max={htg.max():.1f}, mean={htg.mean():.1f}")
if clg_col:
    clg = df[clg_col[0]].values
    print(f"Cooling SP: min={clg.min():.1f}, max={clg.max():.1f}, mean={clg.mean():.1f}")

# Check what fraction of penalties come from night/unoccupied hours
print("\n=== OCCUPIED vs UNOCCUPIED VIOLATIONS ===\n")
occ_cols = [c for c in df.columns if "Zone People Occupant Count" in c and "SPACE1-1" in c]
if occ_cols:
    occ = df[occ_cols[0]].values
    tcol = [c for c in df.columns if "SPACE1-1 THERMAL ZONE:Zone Air Temperature" in c][0]
    temps = df[tcol].values
    occ_violations = 0
    unocc_violations = 0
    for i in range(len(temps)):
        lo = s1_lo(t_out_24h[i])
        hi = s1_hi(t_out_24h[i])
        if temps[i] < lo or temps[i] > hi:
            if occ[i] > 0:
                occ_violations += 1
            else:
                unocc_violations += 1
    print(f"SPACE1-1: occupied violations={occ_violations}, unoccupied violations={unocc_violations}")
    total = occ_violations + unocc_violations
    if total > 0:
        print(f"  {unocc_violations/total*100:.0f}% of violations happen when zone is empty")
