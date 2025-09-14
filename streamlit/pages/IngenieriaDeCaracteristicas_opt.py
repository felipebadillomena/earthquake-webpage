"""
Optimized feature-engineering pipeline for earthquake catalogs.
- Drops unused imports and hardcoded paths
- Vectorizes distance computation (haversine_vector)
- Uses rolling + diff for time features (no per-row Python loops)
- O(n) forward 30‑day max magnitude with two-pointer + deque (replaces O(n^2))
- Computes a/b, MSD and ΔM on sliding event windows (clean loop over windows)

Usage (example):

    from IngenieriaDeCaracteristicas_opt import engineer_features

    df = engineer_features(
        input_path=r"C:/Users/Felipe/Documents/Python/terremoto/UsarLibrerias/JUICE.2001-2012.v1.1",
        center_lat=35.6977,
        center_lon=139.6925,
        radius_m=100_000.0,
        mbin=0.1,
        window_events=50,
        output_csv="datos_procesados.csv"
    )

This returns the processed DataFrame and writes the CSV.
"""
from __future__ import annotations

from collections import deque
from typing import Tuple

import numpy as np
import pandas as pd
from haversine import haversine_vector, Unit
from jenkspy import JenksNaturalBreaks
from seismostats.analysis import estimate_a, estimate_b
import time

from datetime import timedelta
# Keep local Mc estimators as in the original codebase
# (expects a module `EstimateMc.py` available in the project)
from EstimateMc import maxc  # type: ignore


# --------------------------- helpers ---------------------------------
def calcular_std_tiempo(date_list):
    if len(date_list) < 2:
        return timedelta(0)
    diferencias = [
        (date_list[i+1] - date_list[i]).total_seconds()
        for i in range(len(date_list) - 1)
    ]
    std_segundos = np.std(diferencias)
    return timedelta(seconds=std_segundos)
 
def _compute_ab_metrics(mags: np.ndarray, mc: float, delta_m: float) -> Tuple[float, float, float, float]:
    """Return (a_value, b_value, msd, delta_M) for a window of magnitudes.

    - msd: mean square deviation from the Gutenberg–Richter fit, evaluated on M>=Mc
    - delta_M: difference between the largest observed magnitude and the largest
      expected magnitude from the GR fit (a/b)
    """
    if mags.size == 0:
        return (np.nan, np.nan, np.nan, np.nan)

    mags = mags[np.isfinite(mags)]
    if mags.size == 0:
        return (np.nan, np.nan, np.nan, np.nan)

    # a/b using all mags in the window (keeps behavior from the original script)
    a_val = estimate_a(mags, mc, delta_m)
    b_val = estimate_b(mags, mc, delta_m)

    mags_complete = mags[mags >= mc]
    if mags_complete.size == 0 or not np.isfinite(b_val):
        return (a_val, b_val, np.nan, np.nan)

    # Observed vs predicted log10 counts
    N = np.array([np.sum(mags_complete >= m) for m in mags_complete])
    log_N = np.log10(N)
    log_N_pred = a_val - b_val * mags_complete
    msd = np.mean((log_N - log_N_pred) ** 2)

    delta_M = (np.max(mags_complete) - (a_val / b_val)) if (b_val not in (0, np.inf, -np.inf) and np.isfinite(b_val)) else np.nan
    return (a_val, b_val, msd, delta_M)


def _future_max_30d_ns(times_ns: np.ndarray, mags: np.ndarray) -> np.ndarray:
    """For each event i, compute max(MAG) in the forward interval (t_i, t_i+30d].
    O(n) using two pointers + deque. times_ns are int64 nanoseconds since epoch.
    """
    n = len(mags)
    out = np.full(n, np.nan, dtype=float)
    dq: deque[int] = deque()
    j = 0
    delta = np.int64(30 * 24 * 3600 * 1_000_000_000)  # 30 days in ns

    for i in range(n):
        if j < i + 1:
            j = i + 1
            dq.clear()
        limit = times_ns[i] + delta
        # extend window to include future events within 30 days
        while j < n and times_ns[j] <= limit:
            while dq and mags[dq[-1]] <= mags[j]:
                dq.pop()
            dq.append(j)
            j += 1
        # drop indices that are not strictly future
        while dq and dq[0] <= i:
            dq.popleft()
        out[i] = mags[dq[0]] if dq else np.nan
    return out


# --------------------------- pipeline --------------------------------

def engineer_features(
    input_path: str,
    center_lat: float,
    center_lon: float,
    radius_m: float,
    *,
    mbin: float = 0.1,
    window_events: int = 50,
    output_csv: str | None = "datos_procesados.csv",
) -> pd.DataFrame:
    """Build features from a plain-text earthquake catalog.

    The input is expected to contain whitespace-separated columns with
    headers: YR, MO, DY, HR, MI, SC, LON, LAT, DEP, MAG
    """
    # --- load & datetime ---
    cols = ["YR", "MO", "DY", "HR", "MI", "SC", "LON", "LAT", "DEP", "MAG"]
    df = pd.read_csv(input_path, sep=r"\s+", header=None, names=cols, engine="python")

    df_dt = df.rename(columns={"YR": "year", "MO": "month", "DY": "day", "HR": "hour", "MI": "minute", "SC": "second"})
    df["datetime"] = pd.to_datetime(df_dt[["year", "month", "day", "hour", "minute", "second"]], errors="coerce")
    df = df.dropna(subset=["datetime"]).reset_index(drop=True)

    # --- distance filter (vectorized) ---
    coords = df[["LAT", "LON"]].to_numpy()
    centers = np.repeat([[center_lat, center_lon]], len(df), axis=0)
    df["distance_m"] = haversine_vector(coords, centers, Unit.METERS)

    dfr = df.loc[df["distance_m"] <= float(radius_m)].copy()
    if dfr.empty:
        if output_csv:
            # still write an empty CSV with the expected headers
            pd.DataFrame(columns=[
                'datetime','LAT','LON','DEP','rolling_mean_depth_30_days','MAG','T_since_last','b_value','b_i_2','b_i_2_4','b_i_4_6','b_i_6_8','b_i_8_10','max_mag_last_week','std_mag_30_days','sum_mean_square_deviation','delta_M','T_elapsed_time','mean_time_between_events','coefficient_of_variation','sqrt_E_sum','earthquakes_last_30_days','max_MAG_next_30d','mag_class'
            ]).to_csv(output_csv, index=False)
        return dfr

    # --- completeness magnitude Mc (MAXC) ---
    mags_all = dfr["MAG"].to_numpy()
    mc = float(maxc(mags_all, mbin)["Mc"])  # keep original behavior

    # --- keep only events above Mc ---
    dfr = dfr.loc[dfr["MAG"] >= mc].copy()
    if dfr.empty:
        if output_csv:
            pd.DataFrame().to_csv(output_csv, index=False)
        return dfr

    # --- chronological order ---
    dfr = dfr.sort_values("datetime").reset_index(drop=True)

    # --- time-based rolling features (30D, excluding current) ---
    on_col = "datetime"
    dfr["rolling_mean_depth_30_days"] = dfr.rolling(window="30D", closed="left", on=on_col)["DEP"].mean()
    dfr["earthquakes_last_30_days"] = dfr.rolling(window="30D", closed="left", on=on_col)["MAG"].count()
    dfr["max_mag_last_week"] = dfr.rolling(window="7D", closed="left", on=on_col)["MAG"].max()
    dfr["std_mag_30_days"] = dfr.rolling(window="30D", closed="left", on=on_col)["MAG"].std()

    # --- b/a value metrics on sliding event window (exclude current) ---
    delta_m = 0.1
    a_vals: list[float] = []
    b_vals: list[float] = []
    msd_vals: list[float] = []
    dM_vals: list[float] = []

    mags_series = dfr["MAG"]
    # Iterate over windows efficiently: build once, no extra DataFrames
    roll = mags_series.rolling(window=window_events, min_periods=window_events, closed="left")
    for end_idx in range(len(mags_series)):
        # window is [end_idx-window_events, end_idx) due to closed="left"
        start_idx = end_idx - window_events
        if start_idx < 0:
            a_vals.append(0.0)
            b_vals.append(0.0)
            msd_vals.append(0.0)
            dM_vals.append(0.0)
            continue
        window_mags = mags_series.iloc[start_idx:end_idx].to_numpy()
        a, b, msd, dM = _compute_ab_metrics(window_mags, mc=mc, delta_m=delta_m)
        a_vals.append(float(a) if np.isfinite(a) else 0.0)
        b_vals.append(float(b) if np.isfinite(b) else 0.0)
        msd_vals.append(float(msd) if np.isfinite(msd) else 0.0)
        dM_vals.append(float(dM) if np.isfinite(dM) else 0.0)

    dfr["a-value"] = a_vals
    dfr["b_value"] = b_vals
    dfr["sum_mean_square_deviation"] = msd_vals
    dfr["delta_M"] = dM_vals

    # b-value finite differences
    dfr["b_i_2"] = (dfr["b_value"] - dfr["b_value"].shift(2)).fillna(0)
    dfr["b_i_2_4"] = (dfr["b_value"].shift(2) - dfr["b_value"].shift(4)).fillna(0)
    dfr["b_i_4_6"] = (dfr["b_value"].shift(4) - dfr["b_value"].shift(6)).fillna(0)
    dfr["b_i_6_8"] = (dfr["b_value"].shift(6) - dfr["b_value"].shift(8)).fillna(0)
    dfr["b_i_8_10"] = (dfr["b_value"].shift(8) - dfr["b_value"].shift(10)).fillna(0)

    # --- inter-event time features (fast & accurate) ---
    # Diferencia simple entre eventos consecutivos
    dfr["T_since_last"] = dfr["datetime"].diff()

    window_events = int(window_events) if window_events is not None else 1
    lag = max(window_events - 1, 0)   # p.ej., 50 -> 49

    # Asegura dtype datetime
    dfr["datetime"] = pd.to_datetime(dfr["datetime"], errors="coerce")

    #window_events = 50
    lag = window_events - 1  # i a i-49

    # intervalo que incluye la fila i
    t_elapsed = dfr["datetime"] - dfr["datetime"].shift(lag)

    # moverlo una fila hacia abajo: penúltimo --> última
    dfr["T_elapsed_time"] = t_elapsed.shift(1).fillna(pd.Timedelta(0))
   
   
    mean_sec = dfr["T_elapsed_time"].dt.total_seconds() / lag


    # Media y desviación estándar de los tiempos inter-evento en la ventana
    inter_dt_sec = dfr["T_since_last"].dt.total_seconds()

    std_sec = inter_dt_sec.rolling(window=50, min_periods=50).std()
    
     
    dfr["mean_time_between_events"] = pd.to_timedelta(mean_sec, unit="s")
    
    dfr["std_time_between_events"] = pd.to_timedelta(std_sec, unit="s")

    with np.errstate(divide="ignore", invalid="ignore"):
        cov = std_sec / mean_sec
    dfr["coefficient_of_variation"] = np.where(np.isfinite(cov), cov, np.nan)




    # --- sqrt cumulative energy over last `window_events` events (exclude current) ---
    dfr["E"] = np.power(10.0, 1.5 * dfr["MAG"] + 4.8)
    dfr["sqrt_E_sum"] = np.sqrt(dfr["E"].rolling(window=window_events, closed="left").sum())

    # --- forward-looking max magnitude in 30 days (O(n)) ---
    times_ns = dfr["datetime"].astype("int64").to_numpy()
    mags_np = dfr["MAG"].to_numpy(dtype=float)
    dfr["max_MAG_next_30d"] = _future_max_30d_ns(times_ns, mags_np)

    # --- classify next-30d max magnitude into Jenks natural breaks ---
    mags_for_clust = np.nan_to_num(dfr["max_MAG_next_30d"].to_numpy(), nan=mc, posinf=mc, neginf=mc)
    jnb = JenksNaturalBreaks(6)
    jnb.fit(mags_for_clust)
    dfr["mag_class"] = jnb.labels_

    # --- output ---
    cols_out = [
        'datetime','LAT','LON','DEP','rolling_mean_depth_30_days','MAG','T_since_last','b_value','b_i_2','b_i_2_4','b_i_4_6','b_i_6_8','b_i_8_10',
        'max_mag_last_week','std_mag_30_days','sum_mean_square_deviation','delta_M','T_elapsed_time','mean_time_between_events','coefficient_of_variation','sqrt_E_sum','earthquakes_last_30_days','max_MAG_next_30d','mag_class'
    ]
    out = dfr[cols_out].rename(columns={'DEP': 'depth_km'})

    if output_csv:
        out.to_csv(output_csv, index=False)
    return out


if __name__ == "__main__":
    # Example run with the same center/radius from the original script
    # (edit the input_path to your local file)
    start = time.time()
    _ = engineer_features(
        input_path=r"C:/Users/Felipe/Documents/Python/terremoto/UsarLibrerias/JUICE.2001-2012.v1.1",
        center_lat=35.6977,
        center_lon=139.6925,
        radius_m=100_000.0,
        mbin=0.1,
        window_events=50,
        output_csv="datos_procesados2.csv",
    )

    end = time.time()
    print(f"Feature engineering completed in {end - start:.2f} seconds")
