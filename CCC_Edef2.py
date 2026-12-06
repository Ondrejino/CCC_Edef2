import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from pyproj import Geod
from matplotlib.path import Path
from scipy.stats import linregress
import io
import csv
import json
from datetime import datetime

# GLOBÁLNÍ KONSTANTY
METERS_PER_DEGREE = 111320.0

# --- 1. NASTAVENÍ APLIKACE ---
st.set_page_config(page_title="CCC Vyhodnocení dle RVS (D. Adam)", layout="wide")
st.title("CCC Kalibrace a Vyhodnocení (Rakouská metodika RVS 2005)")
st.caption(
    "Kontinuální kontrola hutnění s kalibrací dle rakouských předpisů (RVS / D. Adam): "
    "tuhost MV (Kb) hodnocena výhradně z pojezdů vpřed, počet pojezdů a konvergence (< 5 % / pojezd) ze všech vibračních pojezdů (vpřed i vzad)."
)

# --- 2. DATA PARSER ---
@st.cache_data(show_spinner="Analyzuji hlavičky a načítám surová data stroje...")
def nacti_surova_data(file_bytes):
    sample_text = file_bytes[:50000].decode("utf-8", errors="ignore")
    lines = sample_text.splitlines()
    header_idx = 0
    for i, line in enumerate(lines):
        line_lower = line.lower()
        if "latitude" in line_lower or "lat" in line_lower or "time" in line_lower or "gps:" in line_lower:
            header_idx = i
            break

    header_line = lines[header_idx]
    try:
        sep = csv.Sniffer().sniff(header_line).delimiter
    except Exception:
        sep = ';' if header_line.count(';') > header_line.count(',') else ','

    df = pd.read_csv(io.BytesIO(file_bytes), sep=sep, skiprows=header_idx, on_bad_lines='skip', dtype=str, low_memory=False)
    df.columns = df.columns.astype(str).str.strip().str.replace('"', '').str.replace("'", "")
    return df

def najdi_vychozi_sloupec(columns, klicova_slova):
    for col in columns:
        for slovo in klicova_slova:
            if slovo in str(col).lower():
                return col
    return columns[0] if len(columns) > 0 else None

def nacti_zkousky_csv(uploaded_zkousky):
    df_zk = pd.read_csv(uploaded_zkousky, sep=r'[;,\t]', engine='python', on_bad_lines='skip')
    df_zk.columns = df_zk.columns.astype(str).str.strip().str.replace('"', '').str.replace("'", "")

    col_nazev = next((c for c in df_zk.columns if any(k in str(c).lower() for k in ['nazev', 'id', 'bod'])), df_zk.columns[0])
    col_lat_zk = next((c for c in df_zk.columns if any(k in str(c).lower() for k in ['lat', 'y'])), None)
    col_lon_zk = next((c for c in df_zk.columns if any(k in str(c).lower() for k in ['lon', 'x'])), None)
    col_ei = next((c for c in df_zk.columns if any(k in str(c).lower() for k in ['edef', 'e_def', 'evd', 'e_vd', 'ei', 'e_i', 'modul'])), None)

    if not (col_lat_zk and col_lon_zk and col_ei):
        return None, "Nenalezeny povinné sloupce (Lat, Lon, modul Edef2 / Evd / Ei)."

    df_zk = df_zk.rename(columns={col_nazev: 'ID', col_lat_zk: 'Lat', col_lon_zk: 'Lon', col_ei: 'Ei'})
    df_zk['Lat'] = pd.to_numeric(df_zk['Lat'].astype(str).str.replace(',', '.'), errors='coerce')
    df_zk['Lon'] = pd.to_numeric(df_zk['Lon'].astype(str).str.replace(',', '.'), errors='coerce')
    df_zk['Ei'] = pd.to_numeric(df_zk['Ei'].astype(str).str.replace(',', '.'), errors='coerce')
    df_zk['Aktivní'] = True
    df_zk = df_zk.dropna(subset=['Lat', 'Lon', 'Ei'])
    return df_zk, None

# --- 3. STATISTICKÉ JÁDRO (RAKOUSKÁ METODIKA RVS 2005) ---
def spocitej_model_rvs(ei_vals, mv_vals):
    """
    Lineární regrese dle Grafu 3 (rakouská metodika):
        MV = a * Ei + b
    Osa X = průkazní modul Ei (Edef2 nebo Evd), osa Y = hodnota válce MV (např. Kb).
    """
    x = np.asarray(ei_vals, dtype=float)
    y = np.asarray(mv_vals, dtype=float)
    n = len(x)
    if n < 3:
        return None, "Pro výpočet lineární regrese jsou potřeba alespoň 3 aktivní zkoušky (metodika RVS vyžaduje 9 pro SZZ, resp. 36 pro RZZ)."

    sxx = float(np.sum((x - np.mean(x)) ** 2))
    if sxx <= 1e-12:
        return None, "Všechny aktivní zkoušky mají totožnou hodnotu modulu Ei – regresi nelze určit."

    slope, intercept, r_value, p_value, _ = linregress(x, y)
    y_pred = slope * x + intercept
    residuals = y - y_pred
    sse = float(np.sum(residuals ** 2))
    se = float(np.sqrt(sse / (n - 2)))
    rmse = float(np.sqrt(sse / n))

    model = {
        "metodika": "RVS_2005",
        "a": float(slope),
        "b": float(intercept),
        "r": float(r_value),
        "r2": float(r_value ** 2),
        "p_value": float(p_value),
        "n": int(n),
        "se": se,
        "rmse": rmse,
        "ei_min": float(np.min(x)),
        "ei_max": float(np.max(x)),
        "mv_min": float(np.min(y)),
        "mv_max": float(np.max(y)),
    }
    return model, None

def vypocti_cilove_hodnoty_rvs(target_ei, model):
    """
    Odvození cílových hodnot MV z požadovaného minimálního modulu Ei dle Grafu 3:
      MIN     = MV(0,95 * Ei)
      ME      = MV(1,05 * Ei)
      0.8 MIN = 0,8 * MIN
      MAX     = 1,5 * MIN
    """
    if model["a"] <= 0:
        return None, "Sklon regrese není kladný (a ≤ 0) – model nelze použít pro stanovení cílových hodnot."

    ei_095 = 0.95 * target_ei
    ei_105 = 1.05 * target_ei
    mv_min = model["a"] * ei_095 + model["b"]
    mv_me = model["a"] * ei_105 + model["b"]

    if mv_min <= 0:
        return None, f"Vypočtená hodnota MIN ({mv_min:.2f}) je nekladná – zkontrolujte kalibraci nebo požadovanou hodnotu Ei."

    return {
        "target_ei": float(target_ei),
        "ei_095": float(ei_095),
        "ei_105": float(ei_105),
        "mv_08min": float(0.8 * mv_min),
        "mv_min": float(mv_min),
        "mv_me": float(mv_me),
        "mv_max": float(1.5 * mv_min),
    }, None

def vyhodnot_usek_rvs(df_grid, cil):
    """
    Vyhodnotí všech 5 podmínek rakouské metodiky RVS 2005 nad rastrovanou plochou:
      1. Střední hodnota MV >= ME (z posledních měřicích pojezdů vpřed)
      2. 100 % měřených hodnot MV >= 0,8 * MIN
      3. >= 90 % měřených hodnot MV >= MIN
      4. Pokud 0,8 * MIN <= min(MV) <= MIN, pak 100 % hodnot musí splnit MV <= MAX (= 1,5 * MIN)
      5. Přírůstek střední hodnoty MV na 1 reálný hutnicí pojezd < 5 %
         (zohledňuje skutečný počet pojezdů delta_passes včetně vibračního couvání mezi měřeními vpřed)
    """
    vals = df_grid['kb'].values
    n_total = len(vals)

    mean_mv = float(np.mean(vals))
    min_mv = float(np.min(vals))
    max_mv = float(np.max(vals))
    pct_ge_08min = float(100.0 * np.mean(vals >= cil["mv_08min"]))
    pct_ge_min = float(100.0 * np.mean(vals >= cil["mv_min"]))
    pct_le_max = float(100.0 * np.mean(vals <= cil["mv_max"]))

    # Kritéria 1 až 3
    c1_ok = mean_mv >= cil["mv_me"]
    c2_ok = min_mv >= cil["mv_08min"]
    c3_ok = pct_ge_min >= 90.0

    # Kritérium 4 – podmíněná homogenita horní meze MAX
    c4_triggered = (cil["mv_08min"] <= min_mv <= cil["mv_min"])
    if c4_triggered:
        c4_ok = (max_mv <= cil["mv_max"])
    elif min_mv > cil["mv_min"]:
        c4_ok = True
    else:
        c4_ok = (max_mv <= cil["mv_max"])

    # Kritérium 5 – přírůstek průměrného MV přepočtený na 1 reálný pojezd (< 5 %)
    df_paired = df_grid.dropna(subset=['kb_prev', 'delta_passes'])
    df_paired = df_paired[df_paired['delta_passes'] > 0]
    c5_paired_pct = float(100.0 * len(df_paired) / n_total) if n_total > 0 else 0.0

    if len(df_paired) > 0 and float(df_paired['kb_prev'].mean()) > 0:
        c5_available = True
        c5_mean_last = float(df_paired['kb'].mean())
        c5_mean_prev = float(df_paired['kb_prev'].mean())
        c5_avg_delta_passes = float(df_paired['delta_passes'].mean())
        c5_pct_inc_raw = ((c5_mean_last - c5_mean_prev) / c5_mean_prev) * 100.0

        ratio = c5_mean_last / c5_mean_prev
        if ratio > 0 and c5_avg_delta_passes > 0:
            c5_pct_inc_per_pass = ((ratio ** (1.0 / c5_avg_delta_passes)) - 1.0) * 100.0
        else:
            c5_pct_inc_per_pass = c5_pct_inc_raw / max(c5_avg_delta_passes, 1.0)

        c5_ok = c5_pct_inc_per_pass < 5.0
    else:
        c5_available = False
        c5_mean_last = None
        c5_mean_prev = None
        c5_avg_delta_passes = None
        c5_pct_inc_raw = None
        c5_pct_inc_per_pass = None
        c5_ok = None

    trailing_rev_pct = float(100.0 * (df_grid['trailing_rev_passes'] > 0).mean()) if n_total > 0 else 0.0

    core_ok = c1_ok and c2_ok and c3_ok and c4_ok
    if core_ok and c5_available and c5_ok:
        overall_status = "PASS"
    elif core_ok and not c5_available:
        overall_status = "PARTIAL"
    else:
        overall_status = "FAIL"

    return {
        "mean_mv": mean_mv,
        "min_mv": min_mv,
        "max_mv": max_mv,
        "pct_ge_08min": pct_ge_08min,
        "pct_ge_min": pct_ge_min,
        "pct_le_max": pct_le_max,
        "c1_ok": c1_ok,
        "c2_ok": c2_ok,
        "c3_ok": c3_ok,
        "c4_triggered": c4_triggered,
        "c4_ok": c4_ok,
        "c5_available": c5_available,
        "c5_ok": c5_ok,
        "c5_pct_inc_per_pass": c5_pct_inc_per_pass,
        "c5_pct_inc_raw": c5_pct_inc_raw,
        "c5_avg_delta_passes": c5_avg_delta_passes,
        "c5_mean_last": c5_mean_last,
        "c5_mean_prev": c5_mean_prev,
        "c5_paired_pct": c5_paired_pct,
        "trailing_rev_pct": trailing_rev_pct,
        "overall_status": overall_status,
    }

def odhadni_rozmery_useku(df_grid, grid_size, avg_lat):
    """Odhadne délku a šířku úseku v metrech pomocí hlavních os (PCA) bez závislosti na azimutu."""
    if len(df_grid) < 2:
        return float(grid_size), float(grid_size)
    lat_f = METERS_PER_DEGREE
    lon_f = METERS_PER_DEGREE * np.cos(np.radians(avg_lat))
    x_m = df_grid['cell_lon'].values * lon_f
    y_m = df_grid['cell_lat'].values * lat_f
    coords = np.column_stack((x_m - x_m.mean(), y_m - y_m.mean()))
    cov = np.cov(coords, rowvar=False)
    _, eigvecs = np.linalg.eigh(cov)
    proj = coords @ eigvecs
    spans = np.ptp(proj, axis=0) + grid_size
    return float(np.max(spans)), float(np.min(spans))

def klasifikuj_zonu_mv(val_mv, q33, q67):
    if val_mv <= q33:
        return "Nízké (○)"
    elif val_mv <= q67:
        return "Střední (◇)"
    return "Vysoké (△)"

# --- 4. GEODETICKÉ JÁDRO & POLYGONY ---
def vytvor_geometrii_pasu(df_geom, width_m):
    geod = Geod(ellps="WGS84")
    lon, lat, heading = df_geom['drum_lon'].values, df_geom['drum_lat'].values, df_geom['heading'].values
    length_array = df_geom['step_dist'].values

    fwd_az = heading
    bck_az = (heading + 180) % 360
    fwd_lon, fwd_lat, _ = geod.fwd(lon, lat, fwd_az, length_array / 2)
    bck_lon, bck_lat, _ = geod.fwd(lon, lat, bck_az, length_array / 2)

    right_az, left_az = (heading + 90) % 360, (heading - 90) % 360

    c1_lon, c1_lat, _ = geod.fwd(fwd_lon, fwd_lat, right_az, np.full(len(lon), width_m / 2))
    c2_lon, c2_lat, _ = geod.fwd(bck_lon, bck_lat, right_az, np.full(len(lon), width_m / 2))
    c3_lon, c3_lat, _ = geod.fwd(bck_lon, bck_lat, left_az, np.full(len(lon), width_m / 2))
    c4_lon, c4_lat, _ = geod.fwd(fwd_lon, fwd_lat, left_az, np.full(len(lon), width_m / 2))

    return c1_lon, c1_lat, c2_lon, c2_lat, c3_lon, c3_lat, c4_lon, c4_lat

@st.cache_data(show_spinner="Počítám geodetickou kinematiku (všechny vibrační pojezdy vpřed i vzad)...")
def zpracuj_geodata(df_raw, col_lat, col_lon, col_stiff, col_vib, col_time, col_speed, col_dir, offset_fwd, offset_right, min_speed_kmh, roller_width):
    df = df_raw.copy()
    for col in [col_lat, col_lon, col_stiff, col_vib]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '.'), errors='coerce')

    df['parsed_time'] = pd.to_datetime(df[col_time].astype(str).str.replace(' GMT', ''), utc=True, format='mixed', errors='coerce')
    df = df.dropna(subset=[col_lat, col_lon, 'parsed_time']).sort_values('parsed_time').reset_index(drop=True)
    if len(df) < 5:
        return pd.DataFrame()

    geod = Geod(ellps="WGS84")
    df['smooth_lon'] = df[col_lon].rolling(5, min_periods=1, center=True).mean()
    df['smooth_lat'] = df[col_lat].rolling(5, min_periods=1, center=True).mean()

    step = 2
    fwd_az, _, _ = geod.inv(df['smooth_lon'].shift(step).bfill().values, df['smooth_lat'].shift(step).bfill().values, df['smooth_lon'].values, df['smooth_lat'].values)
    df['heading'] = fwd_az % 360

    if col_dir in df.columns:
        df['is_reverse'] = df[col_dir].astype(str).str.strip().str.startswith('2')
        df.loc[df['is_reverse'], 'heading'] = (df.loc[df['is_reverse'], 'heading'] + 180) % 360
    else:
        df['is_reverse'] = False

    temp_lon, temp_lat, _ = geod.fwd(df[col_lon].values, df[col_lat].values, df['heading'].values, np.full(len(df), offset_fwd))

    heading_right = (df['heading'] + 90) % 360 if offset_right < 0 else (df['heading'] - 90) % 360
    df['drum_lon'], df['drum_lat'], _ = geod.fwd(temp_lon, temp_lat, heading_right, np.full(len(df), abs(offset_right)))

    df['dt'] = df['parsed_time'].diff().dt.total_seconds().replace(0, 0.01).bfill()
    _, _, dist_initial = geod.inv(df['drum_lon'].shift().bfill().values, df['drum_lat'].shift().bfill().values, df['drum_lon'].values, df['drum_lat'].values)

    if col_speed != "Vypočítat z GPS":
        df['speed_kmh'] = pd.to_numeric(df[col_speed].astype(str).str.replace(',', '.'), errors='coerce')
    else:
        df['speed_kmh'] = (dist_initial / df['dt']) * 3.6
        df['speed_kmh'] = df['speed_kmh'].rolling(3, min_periods=1, center=True).mean()

    df['is_vibrating'] = pd.to_numeric(df[col_vib].astype(str).str.replace(',', '.'), errors='coerce').fillna(0) > 0.1

    # Ponecháváme VŠECHNY vibrační pojezdy (vpřed i vzad), aby se spočítal skutečný počet pojezdů a krok mezi měřeními vpřed
    df_valid = df[df['speed_kmh'] >= min_speed_kmh].copy()
    df_vib = df_valid[df_valid['is_vibrating'] == True].copy()

    if not df_vib.empty:
        _, _, dist_valid = geod.inv(df_vib['drum_lon'].shift().bfill().values, df_vib['drum_lat'].shift().bfill().values, df_vib['drum_lon'].values, df_vib['drum_lat'].values)
        df_vib['step_dist'] = np.clip(dist_valid, 0.1, 10.0)

        c1x, c1y, c2x, c2y, c3x, c3y, c4x, c4y = vytvor_geometrii_pasu(df_vib, roller_width)
        df_vib['c1x'], df_vib['c1y'] = c1x, c1y
        df_vib['c2x'], df_vib['c2y'] = c2x, c2y
        df_vib['c3x'], df_vib['c3y'] = c3x, c3y
        df_vib['c4x'], df_vib['c4y'] = c4x, c4y

    return df_vib

# --- 5. EXAKTNÍ RASTERIZACE PŘES MATPLOTLIB PATH (DVOUVRSTVÁ HISTORIE POJEZDŮ) ---
@st.cache_data(show_spinner="Rasterizuji polygony a páruji pojezdy vpřed/vzad...")
def rasterizuj_do_mrizky(df, grid_size, avg_lat, col_stiff, min_pass_gap_s=15.0):
    if df.empty:
        return pd.DataFrame()

    df_work = df[['c1x', 'c1y', 'c2x', 'c2y', 'c3x', 'c3y', 'c4x', 'c4y', col_stiff, 'parsed_time', 'is_reverse']].copy()
    df_work.columns = ['c1x', 'c1y', 'c2x', 'c2y', 'c3x', 'c3y', 'c4x', 'c4y', 'kb', 'time', 'is_reverse']
    # Pro pojezdy vzad nemusí být Kb přítomné – neshazujeme je předem, aby nechyběly v počtu pojezdů
    if df_work.empty:
        return pd.DataFrame()

    lat_f = METERS_PER_DEGREE
    lon_f = METERS_PER_DEGREE * np.cos(np.radians(avg_lat))

    c1x_m, c1y_m = df_work['c1x'].values * lon_f, df_work['c1y'].values * lat_f
    c2x_m, c2y_m = df_work['c2x'].values * lon_f, df_work['c2y'].values * lat_f
    c3x_m, c3y_m = df_work['c3x'].values * lon_f, df_work['c3y'].values * lat_f
    c4x_m, c4y_m = df_work['c4x'].values * lon_f, df_work['c4y'].values * lat_f

    kbs = df_work['kb'].values.astype(float)
    times = pd.to_datetime(df_work['time'], utc=True).dt.tz_localize(None).to_numpy()
    revs = df_work['is_reverse'].values.astype(bool)

    rec_x, rec_y, rec_kb, rec_time, rec_rev = [], [], [], [], []
    for i in range(len(df_work)):
        xs = [c1x_m[i], c2x_m[i], c3x_m[i], c4x_m[i]]
        ys = [c1y_m[i], c2y_m[i], c3y_m[i], c4y_m[i]]

        start_gx = (min(xs) // grid_size) * grid_size
        end_gx = (max(xs) // grid_size) * grid_size + grid_size
        start_gy = (min(ys) // grid_size) * grid_size
        end_gy = (max(ys) // grid_size) * grid_size + grid_size

        poly_path = Path(np.column_stack((xs, ys)))
        g_xs = np.arange(start_gx, end_gx + grid_size, grid_size)
        g_ys = np.arange(start_gy, end_gy + grid_size, grid_size)
        xx, yy = np.meshgrid(g_xs + grid_size / 2, g_ys + grid_size / 2)
        pts = np.column_stack((xx.flatten(), yy.flatten()))

        mask = poly_path.contains_points(pts)
        if np.any(mask):
            hit = pts[mask]
            n_hit = len(hit)
            rec_x.append(np.round(hit[:, 0] - grid_size / 2, 4))
            rec_y.append(np.round(hit[:, 1] - grid_size / 2, 4))
            rec_kb.append(np.full(n_hit, kbs[i], dtype=float))
            rec_time.append(np.repeat(times[i], n_hit))
            rec_rev.append(np.full(n_hit, revs[i], dtype=bool))

    if not rec_x:
        return pd.DataFrame()

    df_raster = pd.DataFrame({
        'grid_x_m': np.concatenate(rec_x),
        'grid_y_m': np.concatenate(rec_y),
        'kb': np.concatenate(rec_kb),
        'time': np.concatenate(rec_time),
        'is_reverse': np.concatenate(rec_rev),
    })

    # Detekce jednotlivých reálných pojezdů v buňce:
    # nový pojezd = jiná buňka NEBO časový rozestup > min_pass_gap_s NEBO změna směru jízdy (vpřed <-> vzad)
    df_raster = df_raster.sort_values(['grid_x_m', 'grid_y_m', 'time']).reset_index(drop=True)

    same_cell = (
        (df_raster['grid_x_m'] == df_raster['grid_x_m'].shift()) &
        (df_raster['grid_y_m'] == df_raster['grid_y_m'].shift())
    )
    dt_sec = df_raster['time'].diff().dt.total_seconds().fillna(0.0)
    dir_changed = (df_raster['is_reverse'] != df_raster['is_reverse'].shift()).fillna(False)
    new_pass = (~same_cell) | (dt_sec > min_pass_gap_s) | dir_changed
    df_raster['pass_seq'] = new_pass.cumsum()

    df_passes = df_raster.groupby('pass_seq', as_index=False).agg(
        grid_x_m=('grid_x_m', 'first'),
        grid_y_m=('grid_y_m', 'first'),
        kb=('kb', 'last'),
        time=('time', 'last'),
        is_reverse=('is_reverse', 'first')
    )

    # Pořadové číslo každého reálného vibračního pojezdu (vpřed i vzad) v buňce
    df_passes['pass_idx'] = df_passes.groupby(['grid_x_m', 'grid_y_m']).cumcount() + 1
    cell_totals = df_passes.groupby(['grid_x_m', 'grid_y_m'], as_index=False).agg(
        pass_count_total=('pass_idx', 'max'),
        rev_pass_count=('is_reverse', 'sum')
    )

    # Hodnoty tuhosti Kb bereme výhradně z pojezdů VPŘED (kde senzor měří správně)
    df_fwd_passes = df_passes[(~df_passes['is_reverse']) & (df_passes['kb'].notna())].copy()
    if df_fwd_passes.empty:
        return pd.DataFrame()

    df_fwd_passes['fwd_rank_from_end'] = df_fwd_passes.groupby(['grid_x_m', 'grid_y_m']).cumcount(ascending=False)
    fwd_counts = df_fwd_passes.groupby(['grid_x_m', 'grid_y_m']).size().rename('pass_count_fwd').reset_index()

    df_last_fwd = df_fwd_passes[df_fwd_passes['fwd_rank_from_end'] == 0][['grid_x_m', 'grid_y_m', 'kb', 'time', 'pass_idx']].rename(
        columns={'pass_idx': 'last_fwd_pass_idx'}
    )
    df_prev_fwd = df_fwd_passes[df_fwd_passes['fwd_rank_from_end'] == 1][['grid_x_m', 'grid_y_m', 'kb', 'pass_idx']].rename(
        columns={'kb': 'kb_prev', 'pass_idx': 'prev_fwd_pass_idx'}
    )

    df_final = df_last_fwd.merge(df_prev_fwd, on=['grid_x_m', 'grid_y_m'], how='left')
    df_final = df_final.merge(cell_totals, on=['grid_x_m', 'grid_y_m'], how='left')
    df_final = df_final.merge(fwd_counts, on=['grid_x_m', 'grid_y_m'], how='left')

    # Skutečný počet pojezdů (vpřed+vzad) mezi předposledním a posledním měřením vpřed
    df_final['delta_passes'] = df_final['last_fwd_pass_idx'] - df_final['prev_fwd_pass_idx']
    # Počet vibračních pojezdů vzad, které ještě proběhly PO posledním měření vpřed
    df_final['trailing_rev_passes'] = df_final['pass_count_total'] - df_final['last_fwd_pass_idx']

    df_final['cell_lon'] = (df_final['grid_x_m'] + grid_size / 2) / lon_f
    df_final['cell_lat'] = (df_final['grid_y_m'] + grid_size / 2) / lat_f
    return df_final.reset_index(drop=True)

def generuj_mrizku_trace(df_grid, cell_size_m, avg_lat, color_val, color_scale, zmin, zmax, name):
    if df_grid.empty:
        return None

    lat_f = METERS_PER_DEGREE
    lon_f = METERS_PER_DEGREE * np.cos(np.radians(avg_lat))
    dx = (cell_size_m / 2) / lon_f
    dy = (cell_size_m / 2) / lat_f

    lons, lats = df_grid['cell_lon'].values, df_grid['cell_lat'].values
    c1x, c1y = lons + dx, lats + dy
    c2x, c2y = lons + dx, lats - dy
    c3x, c3y = lons - dx, lats - dy
    c4x, c4y = lons - dx, lats + dy

    x_vals = np.empty((len(c1x), 6))
    x_vals[:, 0], x_vals[:, 1], x_vals[:, 2], x_vals[:, 3], x_vals[:, 4] = c1x, c2x, c3x, c4x, c1x
    x_vals[:, 5] = np.nan

    y_vals = np.empty((len(c1y), 6))
    y_vals[:, 0], y_vals[:, 1], y_vals[:, 2], y_vals[:, 3], y_vals[:, 4] = c1y, c2y, c3y, c4y, c1y
    y_vals[:, 5] = np.nan

    if isinstance(color_val, str):
        fill_color = color_val
    else:
        norm_val = np.clip((color_val - zmin) / (zmax - zmin) if zmax > zmin else 0, 0, 1)
        fill_color = sample_colorscale(color_scale, [float(norm_val)])[0]

    return go.Scatter(
        x=x_vals.flatten(), y=y_vals.flatten(), fill='toself', mode='lines',
        line=dict(width=0), fillcolor=fill_color, opacity=0.9, name=name,
        hoverinfo='skip', showlegend=False
    )

# --- 6. BOČNÍ PANEL (UI) ---
with st.sidebar:
    st.header("📂 1. Data stroje")
    uploaded_file = st.file_uploader("Nahrát CSV z válce", type=['csv'])

    df_zkousky = pd.DataFrame()
    loaded_model = None
    cal_mode = "Nová kalibrace (CSV zkoušek)"

    if uploaded_file:
        df_raw = nacti_surova_data(uploaded_file.getvalue())

        st.header("⚙️ 2. Senzory")
        col_time = st.selectbox("Čas", df_raw.columns, index=df_raw.columns.get_loc(najdi_vychozi_sloupec(df_raw.columns, ['time', 'cas'])))
        col_lat = st.selectbox("Latitude", df_raw.columns, index=df_raw.columns.get_loc(najdi_vychozi_sloupec(df_raw.columns, ['lat'])))
        col_lon = st.selectbox("Longitude", df_raw.columns, index=df_raw.columns.get_loc(najdi_vychozi_sloupec(df_raw.columns, ['lon'])))
        col_stiff = st.selectbox("Hodnota CCC / MV (Kb)", df_raw.columns, index=df_raw.columns.get_loc(najdi_vychozi_sloupec(df_raw.columns, ['stiff', 'kb', 'cmv', 'mv'])))
        default_dir = najdi_vychozi_sloupec(df_raw.columns, ['dir', 'smer', 'state'])
        col_dir = st.selectbox("Směr (Driving State)", [None] + list(df_raw.columns), index=list(df_raw.columns).index(default_dir) + 1 if default_dir else 0)
        col_vib = st.selectbox("Vibrace", df_raw.columns, index=df_raw.columns.get_loc(najdi_vychozi_sloupec(df_raw.columns, ['amp', 'freq', 'vib'])))
        col_speed = st.selectbox("Rychlost", ["Vypočítat z GPS"] + list(df_raw.columns), index=0)

        st.header("📐 3. Stroj a Rastrování")
        offset_fwd = st.number_input("Posun antény podélně (m)", value=2.80, step=0.05)
        offset_right = st.number_input("Posun antény příčně (m)", value=0.26, step=0.01)
        roller_width = st.number_input("Šířka běhounu (m)", value=2.13, step=0.01)
        grid_size = st.slider("Přesnost Mřížky (m)", 0.2, 1.0, 0.5, 0.1)
        min_speed_kmh = st.number_input("Filtr stání (km/h)", value=0.5, step=0.1)
        min_pass_gap_s = st.number_input(
            "Min. odstup mezi pojezdy téhož směru (s)", value=15.0, min_value=2.0, step=5.0,
            help="Nový pojezd se započítá při změně směru (vpřed/vzad) nebo při návratu do buňky po tomto časovém rozestupu."
        )

        st.header("📍 4. Kalibrace a Požadavky (RVS)")
        cal_mode = st.radio(
            "Režim modelu",
            ["Nová kalibrace (CSV zkoušek)", "Načíst hotovou kalibraci (JSON)"]
        )

        typ_zkousky = st.selectbox(
            "Typ průkazní zkoušky (Ei)",
            ["Statická zatěžovací zkouška – Edef2 (min. 9 měření)", "Rázová zatěžovací zkouška – Evd (min. 36 měření)"]
        )
        je_staticka = typ_zkousky.startswith("Statická")
        min_pocet_zkousek = 9 if je_staticka else 36
        oznaceni_ei = "Edef2" if je_staticka else "Evd"

        target_min_e = st.number_input(f"Požadovaný minimální modul {oznaceni_ei} (Ei) [MPa]", value=45.0, step=5.0)
        polomer_okoli = st.number_input("Poloměr pro průměr MV (m)", value=0.5, step=0.1)

        if cal_mode == "Nová kalibrace (CSV zkoušek)":
            uploaded_zkousky = st.file_uploader(f"Nahrát CSV se zkouškami {oznaceni_ei}", type=['csv'])
            if uploaded_zkousky is not None:
                try:
                    df_zk, err = nacti_zkousky_csv(uploaded_zkousky)
                    if err:
                        st.error(err)
                    else:
                        df_zkousky = df_zk
                        st.success(f"Načteno {len(df_zkousky)} zkoušek {oznaceni_ei}.")
                except Exception as e:
                    st.error(f"Chyba: {e}")
        else:
            uploaded_model = st.file_uploader("Nahrát kalibrační soubor (.json)", type=['json'])
            if uploaded_model is not None:
                try:
                    loaded_model = json.loads(uploaded_model.getvalue().decode("utf-8"))
                    req_keys = {"a", "b", "r", "r2", "p_value", "n", "se", "ei_min", "ei_max", "mv_min", "mv_max"}
                    if loaded_model.get("metodika") != "RVS_2005" or not req_keys.issubset(loaded_model.keys()):
                        st.error("JSON neodpovídá rakouské metodice RVS (regrese MV = a·Ei + b). Vytvořte prosím novou kalibraci.")
                        loaded_model = None
                    else:
                        st.success(f"Načtena kalibrace RVS: {loaded_model.get('nazev', 'Bez názvu')} (R² = {loaded_model['r2']:.3f})")
                except Exception as e:
                    st.error(f"Chyba při čtení JSON: {e}")

            uploaded_ov_zk = st.file_uploader("Ověřovací zkoušky (nepovinné CSV)", type=['csv'])
            if uploaded_ov_zk is not None:
                try:
                    df_zk, err = nacti_zkousky_csv(uploaded_ov_zk)
                    if err:
                        st.error(err)
                    else:
                        df_zkousky = df_zk
                        st.info(f"Načteno {len(df_zkousky)} ověřovacích zkoušek k zobrazení.")
                except Exception as e:
                    st.error(f"Chyba: {e}")

# --- 7. HLAVNÍ LOGIKA A VIZUALIZACE ---
if uploaded_file is not None:
    df_vib = zpracuj_geodata(df_raw, col_lat, col_lon, col_stiff, col_vib, col_time, col_speed, col_dir, offset_fwd, offset_right, min_speed_kmh, roller_width)

    if not df_vib.empty:
        avg_lat = df_vib['drum_lat'].mean()
        df_final = rasterizuj_do_mrizky(df_vib, grid_size, avg_lat, col_stiff, min_pass_gap_s=min_pass_gap_s)

        if not df_final.empty:
            cos_corr = 1 / np.cos(np.radians(avg_lat))
            map_layout = dict(scaleanchor="x", scaleratio=cos_corr, tickformat=".7f", hoverformat=".7f")
            bins = 15

            delka_useku_m, sirka_useku_m = odhadni_rozmery_useku(df_final, grid_size, avg_lat)
            mv_q33, mv_q67 = np.nanpercentile(df_final['kb'], [33.3, 66.7])

            tab1, tab2, tab3, tab4 = st.tabs([
                "🗺️ 1. Mapa Válce (MV)",
                "📈 2. Korelace & Model (RVS)",
                f"🚧 3. Heatmapa ({oznaceni_ei})",
                "🚦 4. Vyhodnocení (RVS)"
            ])

            # Párování bodových zkoušek k mřížce
            korelace_data = []
            if not df_zkousky.empty:
                lat_f, lon_f = METERS_PER_DEGREE, METERS_PER_DEGREE * np.cos(np.radians(avg_lat))
                for _, row in df_zkousky.iterrows():
                    dy = (df_final['cell_lat'] - row['Lat']) * lat_f
                    dx = (df_final['cell_lon'] - row['Lon']) * lon_f
                    vzdal = np.sqrt(dx ** 2 + dy ** 2)

                    if polomer_okoli > 0:
                        in_radius = vzdal <= polomer_okoli
                        if in_radius.any():
                            val_mv = float(df_final.loc[vzdal[in_radius].index, 'kb'].mean())
                            korelace_data.append({
                                'ID': row['ID'], 'Lat': row['Lat'], 'Lon': row['Lon'],
                                'Ei': row['Ei'], 'MV': val_mv,
                                'Zóna MV': klasifikuj_zonu_mv(val_mv, mv_q33, mv_q67),
                                'Aktivní': row['Aktivní']
                            })
                    else:
                        idx_min = vzdal.idxmin()
                        if vzdal[idx_min] < 5.0:
                            val_mv = float(df_final.loc[idx_min, 'kb'])
                            korelace_data.append({
                                'ID': row['ID'], 'Lat': row['Lat'], 'Lon': row['Lon'],
                                'Ei': row['Ei'], 'MV': val_mv,
                                'Zóna MV': klasifikuj_zonu_mv(val_mv, mv_q33, mv_q67),
                                'Aktivní': row['Aktivní']
                            })

            df_kor = pd.DataFrame(korelace_data)

            # --- TAB 1: SUROVÁ MAPA MV (KB) ---
            with tab1:
                st.subheader("Finální povrchová tuhost MV (Poslední vibrační pojezdy vpřed)")

                i1, i2, i3, i4 = st.columns(4)
                i1.metric("Odhadovaná délka úseku", f"{delka_useku_m:.1f} m", "Min. 100 m (dop. 200–500 m)", delta_color="off")
                i2.metric("Odhadovaná šířka úseku", f"{sirka_useku_m:.1f} m")
                i3.metric("Střední hodnota MV (vpřed)", f"{df_final['kb'].mean():.1f}")
                i4.metric(
                    "Ø Počet pojezdů (celkem)",
                    f"{df_final['pass_count_total'].mean():.1f}×",
                    f"z toho vpřed: {df_final['pass_count_fwd'].mean():.1f}× | max {int(df_final['pass_count_total'].max())}×",
                    delta_color="off"
                )

                fig1 = go.Figure()
                zmin, zmax = np.nanpercentile(df_final['kb'], 5), np.nanpercentile(df_final['kb'], 95)
                df_final['color_bin_kb'] = np.clip(np.floor((df_final['kb'] - zmin) / (zmax - zmin + 1e-9) * bins), 0, bins - 1)

                for b in range(bins):
                    df_bin = df_final[df_final['color_bin_kb'] == b]
                    val_center = zmin + (b + 0.5) * ((zmax - zmin) / bins)
                    trace = generuj_mrizku_trace(df_bin, grid_size, avg_lat, val_center, 'Turbo', zmin, zmax, f"MV ~{val_center:.0f}")
                    if trace:
                        fig1.add_trace(trace)

                fig1.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(colorscale='Turbo', cmin=zmin, cmax=zmax, showscale=True, colorbar=dict(title="MV (Kb)")), showlegend=False, hoverinfo='none'))

                if not df_kor.empty:
                    fig1.add_trace(go.Scattergl(
                        x=df_kor['Lon'], y=df_kor['Lat'], mode='markers+text',
                        marker=dict(symbol='cross', size=12, color='white', line=dict(color='black', width=1)),
                        text=df_kor['ID'], textposition="top right", textfont=dict(color="black", size=12, weight="bold"),
                        hovertext=df_kor['Ei'].astype(str) + f" MPa ({df_kor['Zóna MV']})", name="Zkoušky"
                    ))

                fig1.update_layout(yaxis=map_layout, height=700, margin=dict(l=0, r=0, t=0, b=0))
                fig1.update_xaxes(autorange="reversed")
                st.plotly_chart(fig1, use_container_width=True)

            # --- TAB 2: REGRESE A KALIBRAČNÍ MODEL DLE RVS ---
            active_model = None
            cilove_hodnoty = None

            with tab2:
                if cal_mode == "Nová kalibrace (CSV zkoušek)":
                    if df_kor.empty:
                        st.info("Nahrajte CSV se zkouškami v bočním panelu pro výpočet kalibrace dle RVS.")
                    else:
                        st.subheader("Kalibrační úsek a lineární regrese dle RVS 2005 (Graf 3)")
                        st.markdown("**Správa zkoušek (vypněte anomálie; zóny MV vychází z tercilů plochy):**")
                        edited_kor = st.data_editor(
                            df_kor,
                            hide_index=True,
                            use_container_width=True,
                            disabled=['Zóna MV']
                        )
                        active_data = edited_kor[edited_kor['Aktivní'] == True].dropna(subset=['MV', 'Ei'])

                        model, err_msg = spocitej_model_rvs(active_data['Ei'].values, active_data['MV'].values)
                        if err_msg:
                            st.warning(err_msg)
                        else:
                            active_model = model
                            cilove_hodnoty, cil_err = vypocti_cilove_hodnoty_rvs(target_min_e, active_model)

                            zony_pocty = active_data['Zóna MV'].value_counts()
                            n_low = int(zony_pocty.get("Nízké (○)", 0))
                            n_med = int(zony_pocty.get("Střední (◇)", 0))
                            n_high = int(zony_pocty.get("Vysoké (△)", 0))

                            k1, k2, k3, k4 = st.columns(4)
                            k1.metric(
                                "Platnost korelace (R² ≥ 0,50)",
                                f"R² = {active_model['r2']:.3f}",
                                f"r = {active_model['r']:.3f} ({'OK' if active_model['r2'] >= 0.5 and active_model['a'] > 0 else 'NEVYHOVUJE'})",
                                delta_color="normal" if (active_model['r2'] >= 0.5 and active_model['a'] > 0) else "inverse"
                            )
                            k2.metric(
                                f"Počet zkoušek (min. {min_pocet_zkousek})",
                                f"{active_model['n']} ks",
                                "Splněno" if active_model['n'] >= min_pocet_zkousek else f"Chybí {min_pocet_zkousek - active_model['n']} ks",
                                delta_color="normal" if active_model['n'] >= min_pocet_zkousek else "inverse"
                            )
                            k3.metric(
                                "Délka úseku (min. 100 m)",
                                f"{delka_useku_m:.1f} m",
                                "Doporučeno 200–500 m" if delka_useku_m >= 100.0 else "Pod minimem 100 m",
                                delta_color="normal" if delka_useku_m >= 100.0 else "inverse"
                            )
                            k4.metric(
                                "Pokrytí zón MV (○ / ◇ / △)",
                                f"{n_low} / {n_med} / {n_high}",
                                "Všechny 3 zóny pokryty" if (n_low > 0 and n_med > 0 and n_high > 0) else "Chybí některá zóna MV",
                                delta_color="normal" if (n_low > 0 and n_med > 0 and n_high > 0) else "inverse"
                            )

                            if active_model["a"] <= 0:
                                st.error(f"Záporný nebo nulový sklon regrese (a = {active_model['a']:.3f}) – kalibraci nelze použít.")
                            elif active_model["r2"] >= 0.50:
                                st.success(
                                    f"**Kalibrace je platná dle RVS (R² = {active_model['r2']:.3f} ≥ 0,50, r = {active_model['r']:.3f}):** "
                                    f"`MV = {active_model['a']:.4f} · {oznaceni_ei} + {active_model['b']:.2f}` (p = {active_model['p_value']:.4f}, s_e = ±{active_model['se']:.2f})."
                                )
                            else:
                                st.error(
                                    f"**Kalibrace NEVYHOVUJE dle RVS (R² = {active_model['r2']:.3f} < 0,50, r = {active_model['r']:.3f}):** "
                                    f"Korelace je příliš slabá pro stanovení cílových hodnot MV."
                                )

                            if active_model["n"] < min_pocet_zkousek:
                                st.warning(
                                    f"Počet aktivních zkoušek ({active_model['n']}) je nižší než požadavek rakouské metodiky "
                                    f"({min_pocet_zkousek} měření pro zvolený typ zkoušky). Výsledky jsou pouze orientační."
                                )
                            if delka_useku_m < 100.0:
                                st.warning(f"Odhadovaná délka úseku ({delka_useku_m:.1f} m) nedosahuje normového minima 100 m (prakticky doporučeno 200–500 m).")

                            if cil_err:
                                st.error(cil_err)
                            else:
                                t1, t2, t3, t4 = st.columns(4)
                                t1.metric("0,8 · MIN (100 % plochy ≥)", f"{cilove_hodnoty['mv_08min']:.1f}")
                                t2.metric(f"MIN (pro 0,95·Ei = {cilove_hodnoty['ei_095']:.1f} MPa)", f"{cilove_hodnoty['mv_min']:.1f}")
                                t3.metric(f"ME (pro 1,05·Ei = {cilove_hodnoty['ei_105']:.1f} MPa)", f"{cilove_hodnoty['mv_me']:.1f}")
                                t4.metric("MAX = 1,5 · MIN (podmíněně ≤)", f"{cilove_hodnoty['mv_max']:.1f}")

                            x_min_g = min(float(active_data['Ei'].min()), target_min_e * 0.90) * 0.92
                            x_max_g = max(float(active_data['Ei'].max()), target_min_e * 1.10) * 1.08
                            x_line = np.linspace(max(0.0, x_min_g), x_max_g, 120)
                            y_line = active_model['a'] * x_line + active_model['b']

                            fig2 = go.Figure()
                            fig2.add_trace(go.Scatter(x=x_line, y=y_line, mode='lines', name='Regresní přímka MV = f(Ei)', line=dict(color='#111827', width=2.5)))

                            symbol_map = {
                                "Nízké (○)": ("circle", "#ef4444"),
                                "Střední (◇)": ("diamond", "#f59e0b"),
                                "Vysoké (△)": ("triangle-up", "#22c55e")
                            }
                            for zona, (sym, clr) in symbol_map.items():
                                sub = active_data[active_data['Zóna MV'] == zona]
                                if not sub.empty:
                                    fig2.add_trace(go.Scatter(
                                        x=sub['Ei'], y=sub['MV'], mode='markers+text',
                                        name=f'Zkoušky – {zona}', text=sub['ID'], textposition="top center",
                                        marker=dict(size=12, color=clr, symbol=sym, line=dict(color='black', width=1))
                                    ))

                            inactive_data = edited_kor[edited_kor['Aktivní'] == False]
                            if not inactive_data.empty:
                                fig2.add_trace(go.Scatter(
                                    x=inactive_data['Ei'], y=inactive_data['MV'], mode='markers',
                                    name='Vyřazené', text=inactive_data['ID'],
                                    marker=dict(size=10, color='gray', symbol='x')
                                ))

                            if cilove_hodnoty is not None:
                                fig2.add_vline(x=cilove_hodnoty['ei_095'], line_dash="dash", line_color="#f97316", annotation_text=f"0,95·Ei ({cilove_hodnoty['ei_095']:.1f})")
                                fig2.add_vline(x=target_min_e, line_dash="dot", line_color="#6b7280", annotation_text=f"Ei ({target_min_e:.1f})", annotation_position="bottom right")
                                fig2.add_vline(x=cilove_hodnoty['ei_105'], line_dash="dash", line_color="#16a34a", annotation_text=f"1,05·Ei ({cilove_hodnoty['ei_105']:.1f})")

                                fig2.add_hline(y=cilove_hodnoty['mv_08min'], line_dash="dot", line_color="#dc2626", annotation_text=f"0,8·MIN = {cilove_hodnoty['mv_08min']:.1f}")
                                fig2.add_hline(y=cilove_hodnoty['mv_min'], line_dash="dash", line_color="#f97316", annotation_text=f"MIN = {cilove_hodnoty['mv_min']:.1f}")
                                fig2.add_hline(y=cilove_hodnoty['mv_me'], line_dash="dash", line_color="#16a34a", annotation_text=f"ME = {cilove_hodnoty['mv_me']:.1f}")
                                fig2.add_hline(y=cilove_hodnoty['mv_max'], line_dash="dot", line_color="#7c3aed", annotation_text=f"MAX = 1,5·MIN = {cilove_hodnoty['mv_max']:.1f}")

                            fig2.update_layout(
                                xaxis_title=f"Průkazní modul {oznaceni_ei} (Ei) [MPa]",
                                yaxis_title="Hodnota CCC válce MV (Kb)",
                                height=560
                            )
                            st.plotly_chart(fig2, use_container_width=True)

                            with st.expander("💾 Exportovat kalibraci RVS pro přenos na kontrolovaný úsek (.json)"):
                                col_e1, col_e2 = st.columns(2)
                                cal_name = col_e1.text_input("Název kalibrace / úseku", value="RVS_kalibrace")
                                cal_note = col_e2.text_input("Poznámka (materiál, skladba, stroj, režim vibrace)", value="Konstantní provozní parametry válce dle RVS 2005")

                                export_payload = {
                                    **active_model,
                                    "nazev": cal_name,
                                    "poznamka": cal_note,
                                    "typ_zkousky": typ_zkousky,
                                    "vytvoreno": datetime.now().strftime("%Y-%m-%d %H:%M"),
                                    "delka_kalibracniho_useku_m": round(delka_useku_m, 1),
                                    "stroj_parametry": {
                                        "offset_fwd": offset_fwd,
                                        "offset_right": offset_right,
                                        "roller_width": roller_width,
                                        "grid_size": grid_size,
                                        "polomer_okoli": polomer_okoli,
                                        "min_pass_gap_s": min_pass_gap_s
                                    }
                                }
                                st.download_button(
                                    label="⬇️ Stáhnout kalibrační model RVS (.json)",
                                    data=json.dumps(export_payload, indent=2, ensure_ascii=False),
                                    file_name=f"{cal_name}.json",
                                    mime="application/json"
                                )
                else:
                    if loaded_model is None:
                        st.info("Nahrajte uložený kalibrační soubor `.json` (RVS) v bočním panelu.")
                    else:
                        active_model = loaded_model
                        cilove_hodnoty, cil_err = vypocti_cilove_hodnoty_rvs(target_min_e, active_model)

                        st.subheader(f"Načtený kalibrační model RVS: {active_model.get('nazev', 'Bez názvu')}")
                        if active_model.get("poznamka"):
                            st.caption(f"Poznámka: {active_model['poznamka']} | Typ: {active_model.get('typ_zkousky', '—')} | Vytvořeno: {active_model.get('vytvoreno', '—')}")

                        sp = active_model.get("stroj_parametry", {})
                        diffs = []
                        if sp:
                            if abs(sp.get("offset_fwd", offset_fwd) - offset_fwd) > 1e-3:
                                diffs.append(f"podélný offset ({sp['offset_fwd']} m vs. {offset_fwd} m)")
                            if abs(sp.get("offset_right", offset_right) - offset_right) > 1e-3:
                                diffs.append(f"příčný offset ({sp['offset_right']} m vs. {offset_right} m)")
                            if abs(sp.get("roller_width", roller_width) - roller_width) > 1e-3:
                                diffs.append(f"šířka běhounu ({sp['roller_width']} m vs. {roller_width} m)")
                        if diffs:
                            st.warning("Nastavení stroje se liší od uložené kalibrace: " + ", ".join(diffs) + ".")

                        if active_model["r2"] < 0.50:
                            st.error(f"Načtená kalibrace má R² = {active_model['r2']:.3f} < 0,50 (nesplňuje podmínku platnosti RVS).")

                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Rovnice MV = f(Ei)", f"{active_model['a']:.3f}·Ei + {active_model['b']:.1f}")
                        c2.metric("R² / r", f"{active_model['r2']:.3f} / {active_model['r']:.3f}")
                        c3.metric("Chyba regrese s_e", f"±{active_model['se']:.2f} (n={active_model['n']})")
                        c4.metric("Kalibrovaný rozsah MV", f"{active_model['mv_min']:.1f} – {active_model['mv_max']:.1f}")

                        if cil_err:
                            st.error(cil_err)
                        else:
                            t1, t2, t3, t4 = st.columns(4)
                            t1.metric("0,8 · MIN", f"{cilove_hodnoty['mv_08min']:.1f}")
                            t2.metric("MIN (0,95·Ei)", f"{cilove_hodnoty['mv_min']:.1f}")
                            t3.metric("ME (1,05·Ei)", f"{cilove_hodnoty['mv_me']:.1f}")
                            t4.metric("MAX (1,5·MIN)", f"{cilove_hodnoty['mv_max']:.1f}")

                            x_lo = min(active_model["ei_min"], target_min_e * 0.85) * 0.9
                            x_hi = max(active_model["ei_max"], target_min_e * 1.15) * 1.1
                            x_line = np.linspace(max(0.0, x_lo), x_hi, 120)
                            y_line = active_model['a'] * x_line + active_model['b']

                            fig2 = go.Figure()
                            fig2.add_trace(go.Scatter(x=x_line, y=y_line, mode='lines', name='Kalibrační přímka MV = f(Ei)', line=dict(color='#111827', width=2.5)))
                            if not df_kor.empty:
                                fig2.add_trace(go.Scatter(
                                    x=df_kor['Ei'], y=df_kor['MV'], mode='markers+text',
                                    name='Ověřovací zkoušky', text=df_kor['ID'], textposition="top center",
                                    marker=dict(size=11, color='orange', symbol='diamond', line=dict(color='black', width=1))
                                ))
                            fig2.add_vline(x=cilove_hodnoty['ei_095'], line_dash="dash", line_color="#f97316", annotation_text="0,95·Ei")
                            fig2.add_vline(x=cilove_hodnoty['ei_105'], line_dash="dash", line_color="#16a34a", annotation_text="1,05·Ei")
                            fig2.add_hline(y=cilove_hodnoty['mv_08min'], line_dash="dot", line_color="#dc2626", annotation_text=f"0,8·MIN = {cilove_hodnoty['mv_08min']:.1f}")
                            fig2.add_hline(y=cilove_hodnoty['mv_min'], line_dash="dash", line_color="#f97316", annotation_text=f"MIN = {cilove_hodnoty['mv_min']:.1f}")
                            fig2.add_hline(y=cilove_hodnoty['mv_me'], line_dash="dash", line_color="#16a34a", annotation_text=f"ME = {cilove_hodnoty['mv_me']:.1f}")
                            fig2.add_hline(y=cilove_hodnoty['mv_max'], line_dash="dot", line_color="#7c3aed", annotation_text=f"MAX = {cilove_hodnoty['mv_max']:.1f}")
                            fig2.update_layout(xaxis_title=f"Modul {oznaceni_ei} (Ei) [MPa]", yaxis_title="Hodnota CCC válce MV (Kb)", height=500)
                            st.plotly_chart(fig2, use_container_width=True)

            # Výpočet ekvivalentního modulu Ei z inverze kalibrační přímky (pro Tab 3)
            model_valid = (active_model is not None) and (cilove_hodnoty is not None) and (active_model["a"] > 0)
            if model_valid:
                df_final['Ei_pred'] = (df_final['kb'] - active_model['b']) / active_model['a']

            # --- TAB 3: HEATMAPA MODULU Ei ---
            with tab3:
                if not model_valid:
                    st.info("Vytvořte nebo načtěte platný kalibrační model (s kladným sklonem) v Tabu 2.")
                else:
                    st.subheader(f"Predikovaná Inženýrská Mapa (Heatmapa {oznaceni_ei} z inverze přímky RVS)")
                    if active_model["r2"] < 0.50:
                        st.warning(f"Upozornění: Kalibrace má R² = {active_model['r2']:.3f} < 0,50 (nesplňuje podmínku platnosti RVS).")

                    fig3 = go.Figure()
                    emin = max(0.0, float(np.nanpercentile(df_final['Ei_pred'], 5)))
                    emax = max(emin + 10.0, float(np.nanpercentile(df_final['Ei_pred'], 95)))

                    df_final['color_bin_edef'] = np.clip(np.floor((df_final['Ei_pred'] - emin) / (emax - emin + 1e-9) * bins), 0, bins - 1)
                    for b in range(bins):
                        df_bin = df_final[df_final['color_bin_edef'] == b]
                        val_center = emin + (b + 0.5) * ((emax - emin) / bins)
                        trace = generuj_mrizku_trace(df_bin, grid_size, avg_lat, val_center, 'Viridis', emin, emax, f"{oznaceni_ei} ~{val_center:.0f}")
                        if trace:
                            fig3.add_trace(trace)

                    fig3.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(colorscale='Viridis', cmin=emin, cmax=emax, showscale=True, colorbar=dict(title=f"{oznaceni_ei} [MPa]")), showlegend=False, hoverinfo='none'))

                    if not df_kor.empty:
                        fig3.add_trace(go.Scattergl(
                            x=df_kor['Lon'], y=df_kor['Lat'], mode='markers+text',
                            marker=dict(symbol='cross', size=12, color='white', line=dict(color='black', width=1)),
                            text=df_kor['ID'], textposition="top right", textfont=dict(color="black", size=12, weight="bold"),
                            hovertext=df_kor['Ei'].astype(str) + " MPa", name="Zkoušky"
                        ))

                    fig3.update_layout(yaxis=map_layout, height=700, margin=dict(l=0, r=0, t=0, b=0))
                    fig3.update_xaxes(autorange="reversed")
                    st.plotly_chart(fig3, use_container_width=True)
                    st.caption(
                        f"Přepočet z inverze kalibrační přímky Ei = (MV − {active_model['b']:.2f}) / {active_model['a']:.4f}. "
                        f"Škála nastavena na 5.–95. percentil ({emin:.1f} – {emax:.1f} MPa)."
                    )

            # --- TAB 4: VYHODNOCENÍ DLE RAKOUSKÉ METODIKY RVS 2005 ---
            with tab4:
                if not model_valid:
                    st.info("Vytvořte nebo načtěte platný kalibrační model (s kladným sklonem) v Tabu 2.")
                else:
                    st.subheader(f"Vyhodnocení úseku dle rakouské metodiky RVS 2005 (Požadavek {oznaceni_ei} ≥ {target_min_e:.1f} MPa)")

                    if active_model["r2"] < 0.50:
                        st.error(f"POZOR: Kalibrace nesplňuje podmínku platnosti RVS (R² = {active_model['r2']:.3f} < 0,50). Výsledek vyhodnocení nelze považovat za průkazný.")

                    eval_rvs = vyhodnot_usek_rvs(df_final, cilove_hodnoty)

                    if eval_rvs["overall_status"] == "PASS":
                        st.success("**CELKOVÝ VERDIKT: ÚSEK VYHOVUJE** – všechna kritéria rakouské metodiky RVS 2005 byla splněna.")
                    elif eval_rvs["overall_status"] == "PARTIAL":
                        st.warning(
                            "**CELKOVÝ VERDIKT: PODMÍNĚNĚ VYHOVUJE (chybí data předchozího měřicího pojezdu)** – "
                            "všechna plošná kritéria (1–4) jsou splněna, ale v CSV nebyl detekován druhý pojezd vpřed pro ověření konvergence (< 5 %)."
                        )
                    else:
                        st.error("**CELKOVÝ VERDIKT: ÚSEK NEVYHOVUJE** – alespoň jedno z kritérií rakouské metodiky RVS 2005 nebylo splněno.")

                    if eval_rvs["c4_triggered"]:
                        c4_stav = "✅ SPLNĚNO" if eval_rvs["c4_ok"] else "❌ NESPLNĚNO"
                        c4_detail = f"Aktivováno (0,8·MIN ≤ min(MV)={eval_rvs['min_mv']:.1f} ≤ MIN): max(MV) = {eval_rvs['max_mv']:.1f} vs. MAX = {cilove_hodnoty['mv_max']:.1f} ({eval_rvs['pct_le_max']:.1f} % ≤ MAX)"
                    elif eval_rvs["min_mv"] > cilove_hodnoty["mv_min"]:
                        c4_stav = "✅ NEAKTIVOVÁNO"
                        c4_detail = f"Neaktivuje se (min(MV) = {eval_rvs['min_mv']:.1f} > MIN = {cilove_hodnoty['mv_min']:.1f})"
                    else:
                        c4_stav = "⚠️ VIZ KRITÉRIUM 2"
                        c4_detail = f"min(MV) < 0,8·MIN; max(MV) = {eval_rvs['max_mv']:.1f} vs. MAX = {cilove_hodnoty['mv_max']:.1f}"

                    if eval_rvs["c5_available"]:
                        c5_stav = "✅ SPLNĚNO" if eval_rvs["c5_ok"] else "❌ NESPLNĚNO"
                        c5_detail = (
                            f"{eval_rvs['c5_pct_inc_per_pass']:+.2f} % / 1 reálný pojezd "
                            f"(mezi měřeními vpřed {eval_rvs['c5_pct_inc_raw']:+.2f} % za Ø {eval_rvs['c5_avg_delta_passes']:.2f} pojezdů; "
                            f"{eval_rvs['c5_mean_prev']:.1f} → {eval_rvs['c5_mean_last']:.1f}; spárováno {eval_rvs['c5_paired_pct']:.1f} % plochy)"
                        )
                    else:
                        c5_stav = "⚠️ NELZE OVĚŘIT"
                        c5_detail = "V datech není žádná buňka s ≥ 2 měřicími pojezdy vpřed."

                    df_kriteria = pd.DataFrame([
                        {
                            "Kritérium RVS": "1. Střední hodnota (MV̄ ≥ ME)",
                            "Požadavek": f"≥ {cilove_hodnoty['mv_me']:.1f}",
                            "Naměřeno": f"MV̄ = {eval_rvs['mean_mv']:.1f}",
                            "Výsledek": "✅ SPLNĚNO" if eval_rvs["c1_ok"] else "❌ NESPLNĚNO"
                        },
                        {
                            "Kritérium RVS": "2. Spodní limit 100 % plochy (MV ≥ 0,8·MIN)",
                            "Požadavek": f"100 % ≥ {cilove_hodnoty['mv_08min']:.1f}",
                            "Naměřeno": f"{eval_rvs['pct_ge_08min']:.2f} % (min = {eval_rvs['min_mv']:.1f})",
                            "Výsledek": "✅ SPLNĚNO" if eval_rvs["c2_ok"] else "❌ NESPLNĚNO"
                        },
                        {
                            "Kritérium RVS": "3. Podíl nad minimem (≥ 90 % plochy MV ≥ MIN)",
                            "Požadavek": f"≥ 90,0 % nad {cilove_hodnoty['mv_min']:.1f}",
                            "Naměřeno": f"{eval_rvs['pct_ge_min']:.2f} %",
                            "Výsledek": "✅ SPLNĚNO" if eval_rvs["c3_ok"] else "❌ NESPLNĚNO"
                        },
                        {
                            "Kritérium RVS": "4. Podmíněná homogenita (pokud 0,8·MIN ≤ min ≤ MIN → 100 % ≤ 1,5·MIN)",
                            "Požadavek": f"max ≤ {cilove_hodnoty['mv_max']:.1f} (je-li aktivováno)",
                            "Naměřeno": c4_detail,
                            "Výsledek": c4_stav
                        },
                        {
                            "Kritérium RVS": "5. Konvergence hutnění (přírůstek MV̄ na 1 reálný pojezd < 5 %)",
                            "Požadavek": "< +5,0 % / pojezd",
                            "Naměřeno": c5_detail,
                            "Výsledek": c5_stav
                        },
                    ])
                    st.dataframe(df_kriteria, hide_index=True, use_container_width=True)

                    if eval_rvs["trailing_rev_pct"] > 5.0:
                        st.info(
                            f"Provozní poznámka (vpřed/vzad): Na **{eval_rvs['trailing_rev_pct']:.1f} %** plochy následoval po posledním měřeném pojezdu vpřed "
                            f"ještě minimálně jeden vibrační pojezd vzad (vyřazený z tuhosti Kb). Skutečné finální zhutnění je tak na straně bezpečnosti oproti zobrazené mapě."
                        )

                    if eval_rvs["c5_available"] and eval_rvs["c5_pct_inc_per_pass"] < -5.0:
                        st.info(
                            f"Geotechnická poznámka: Přepočtená střední hodnota MV klesla o {abs(eval_rvs['c5_pct_inc_per_pass']):.1f} % / pojezd. "
                            f"Ověřte, zda nedochází k rozvolňování povrchu (přehutnění) nebo vytlačování okraje."
                        )

                    # Rozdělení plochy do 5 pásem RVS
                    df_z_crit = df_final[df_final['kb'] < cilove_hodnoty['mv_08min']]
                    df_z_tol = df_final[(df_final['kb'] >= cilove_hodnoty['mv_08min']) & (df_final['kb'] < cilove_hodnoty['mv_min'])]
                    df_z_min_me = df_final[(df_final['kb'] >= cilove_hodnoty['mv_min']) & (df_final['kb'] < cilove_hodnoty['mv_me'])]
                    df_z_me_max = df_final[(df_final['kb'] >= cilove_hodnoty['mv_me']) & (df_final['kb'] <= cilove_hodnoty['mv_max'])]
                    df_z_over = df_final[df_final['kb'] > cilove_hodnoty['mv_max']]

                    cell_area = grid_size ** 2
                    total_cells = len(df_final)
                    total_area = total_cells * cell_area
                    p_crit = 100.0 * len(df_z_crit) / total_cells
                    p_tol = 100.0 * len(df_z_tol) / total_cells
                    p_min_me = 100.0 * len(df_z_min_me) / total_cells
                    p_me_max = 100.0 * len(df_z_me_max) / total_cells
                    p_over = 100.0 * len(df_z_over) / total_cells

                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("Hodnocená plocha", f"{total_area:.1f} m²")
                    m2.metric("🟥 < 0,8·MIN (0 %)", f"{p_crit:.1f} %", f"{len(df_z_crit)*cell_area:.1f} m²", delta_color="off")
                    m3.metric("🟧 0,8·MIN – MIN (≤10 %)", f"{p_tol:.1f} %", f"{len(df_z_tol)*cell_area:.1f} m²", delta_color="off")
                    m4.metric("🟩 MIN – MAX", f"{p_min_me + p_me_max:.1f} %", f"{(len(df_z_min_me)+len(df_z_me_max))*cell_area:.1f} m²", delta_color="off")
                    m5.metric("🟪 > MAX (1,5·MIN)", f"{p_over:.1f} %", f"{len(df_z_over)*cell_area:.1f} m²", delta_color="off")

                    extrap_mask = (df_final['kb'] < active_model['mv_min']) | (df_final['kb'] > active_model['mv_max'])
                    extrap_pct = 100.0 * extrap_mask.mean()
                    if extrap_pct > 5.0:
                        st.warning(
                            f"Pozor na extrapolaci: **{extrap_pct:.1f} %** plochy leží mimo kalibrovaný rozsah "
                            f"MV ({active_model['mv_min']:.1f}–{active_model['mv_max']:.1f})."
                        )

                    fig4 = go.Figure()
                    tr_crit = generuj_mrizku_trace(df_z_crit, grid_size, avg_lat, 'rgba(239, 68, 68, 0.92)', 'Turbo', 0, 1, f"MV < 0,8·MIN ({p_crit:.1f} %) – nepřípustné")
                    tr_tol = generuj_mrizku_trace(df_z_tol, grid_size, avg_lat, 'rgba(249, 115, 22, 0.90)', 'Turbo', 0, 1, f"0,8·MIN ≤ MV < MIN ({p_tol:.1f} %) – max. 10 %")
                    tr_min_me = generuj_mrizku_trace(df_z_min_me, grid_size, avg_lat, 'rgba(134, 239, 172, 0.90)', 'Turbo', 0, 1, f"MIN ≤ MV < ME ({p_min_me:.1f} %)")
                    tr_me_max = generuj_mrizku_trace(df_z_me_max, grid_size, avg_lat, 'rgba(22, 163, 74, 0.90)', 'Turbo', 0, 1, f"ME ≤ MV ≤ MAX ({p_me_max:.1f} %)")
                    tr_over = generuj_mrizku_trace(df_z_over, grid_size, avg_lat, 'rgba(147, 51, 234, 0.85)', 'Turbo', 0, 1, f"MV > MAX = 1,5·MIN ({p_over:.1f} %)")

                    for tr in (tr_crit, tr_tol, tr_min_me, tr_me_max, tr_over):
                        if tr:
                            tr.showlegend = True
                            fig4.add_trace(tr)

                    if not df_kor.empty:
                        fig4.add_trace(go.Scattergl(
                            x=df_kor['Lon'], y=df_kor['Lat'], mode='markers+text',
                            marker=dict(symbol='cross', size=12, color='white', line=dict(color='black', width=1)),
                            text=df_kor['ID'], textposition="top right", textfont=dict(color="black", size=12, weight="bold"),
                            hovertext=df_kor['Ei'].astype(str) + " MPa", name="Zkoušky", showlegend=False
                        ))

                    fig4.update_layout(yaxis=map_layout, height=650, margin=dict(l=0, r=0, t=0, b=0), showlegend=True, legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01))
                    fig4.update_xaxes(autorange="reversed")
                    st.plotly_chart(fig4, use_container_width=True)

                    fig_hist = go.Figure()
                    fig_hist.add_trace(go.Histogram(x=df_final['kb'], nbinsx=40, marker_color='#3b82f6', opacity=0.75, name='Rozdělení MV (poslední pojezd vpřed)'))
                    fig_hist.add_vline(x=cilove_hodnoty['mv_08min'], line_dash="dot", line_color="#dc2626", annotation_text=f"0,8·MIN ({cilove_hodnoty['mv_08min']:.1f})")
                    fig_hist.add_vline(x=cilove_hodnoty['mv_min'], line_dash="dash", line_color="#f97316", annotation_text=f"MIN ({cilove_hodnoty['mv_min']:.1f})")
                    fig_hist.add_vline(x=cilove_hodnoty['mv_me'], line_dash="dash", line_color="#16a34a", annotation_text=f"ME ({cilove_hodnoty['mv_me']:.1f})")
                    fig_hist.add_vline(x=eval_rvs['mean_mv'], line_width=2.5, line_color="#111827", annotation_text=f"MV̄ ({eval_rvs['mean_mv']:.1f})", annotation_position="bottom right")
                    fig_hist.add_vline(x=cilove_hodnoty['mv_max'], line_dash="dot", line_color="#7c3aed", annotation_text=f"MAX ({cilove_hodnoty['mv_max']:.1f})")
                    fig_hist.update_layout(title="Distribuce hodnot MV na úseku oproti limitům RVS", xaxis_title="MV (Kb)", yaxis_title="Počet buněk mřížky", height=320, margin=dict(l=20, r=20, t=40, b=30))
                    st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.error("Žádná data neprošla filtrem (Nenalezeny vibrační pojezdy vpřed s platnou hodnotou MV).")
    else:
        st.error("Žádná data neprošla filtrem (Nenalezeny vibrační pojezdy).")
