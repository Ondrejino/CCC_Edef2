import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from pyproj import Geod
from matplotlib.path import Path
from scipy.stats import linregress, t as student_t
import io
import csv
import json
from datetime import datetime

# GLOBÁLNÍ KONSTANTY
METERS_PER_DEGREE = 111320.0

# --- 1. NASTAVENÍ APLIKACE ---
st.set_page_config(page_title="CCC Prediktor Edef2", layout="wide")
st.title("CCC Prediktor Edef2 (Metodika navržená v rámci diplomové práce)")
st.caption(
    "Prediktivní transformace relativních hodnot válce (tuhost Kb z posledních vibračních pojezdů vpřed) na modul Edef,2 "
    "včetně statistického intervalu predikce (značení dle Melouna a Militkého, 2004), kontroly provozních parametrů stroje "
    "a dvouvrstvé evidence pojezdů (vpřed/vzad)."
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

def najdi_vychozi_sloupec(columns, klicova_slova, fallback_first=True):
    for col in columns:
        for slovo in klicova_slova:
            if slovo in str(col).lower():
                return col
    return columns[0] if (fallback_first and len(columns) > 0) else None

def nacti_zkousky_csv(uploaded_zkousky):
    df_zk = pd.read_csv(uploaded_zkousky, sep=r'[;,\t]', engine='python', on_bad_lines='skip')
    df_zk.columns = df_zk.columns.astype(str).str.strip().str.replace('"', '').str.replace("'", "")

    col_nazev = next((c for c in df_zk.columns if any(k in str(c).lower() for k in ['nazev', 'id', 'bod'])), df_zk.columns[0])
    col_lat_zk = next((c for c in df_zk.columns if any(k in str(c).lower() for k in ['lat', 'y'])), None)
    col_lon_zk = next((c for c in df_zk.columns if any(k in str(c).lower() for k in ['lon', 'x'])), None)
    col_edef = next((c for c in df_zk.columns if any(k in str(c).lower() for k in ['edef', 'e_def', 'evd', 'e_vd', 'ei', 'modul'])), None)

    if not (col_lat_zk and col_lon_zk and col_edef):
        return None, "Nenalezeny povinné sloupce (Lat, Lon, Edef2 / Evd)."

    df_zk = df_zk.rename(columns={col_nazev: 'ID', col_lat_zk: 'Lat', col_lon_zk: 'Lon', col_edef: 'Edef2'})
    df_zk['Lat'] = pd.to_numeric(df_zk['Lat'].astype(str).str.replace(',', '.'), errors='coerce')
    df_zk['Lon'] = pd.to_numeric(df_zk['Lon'].astype(str).str.replace(',', '.'), errors='coerce')
    df_zk['Edef2'] = pd.to_numeric(df_zk['Edef2'].astype(str).str.replace(',', '.'), errors='coerce')
    df_zk['Aktivní'] = True
    df_zk = df_zk.dropna(subset=['Lat', 'Lon', 'Edef2'])
    return df_zk, None

def normalizuj_nacteny_model(raw_model):
    """Zajistí kompatibilitu nového značení (b1, b2, sigma_hat) i starších JSON souborů (a, b, se)."""
    model = dict(raw_model)
    if "b1" not in model and "a" in model:
        model["b1"] = float(model["a"])
    if "b2" not in model and "b" in model:
        model["b2"] = float(model["b"])
    if "sigma_hat" not in model and "se" in model:
        model["sigma_hat"] = float(model["se"])
    return model

# --- 3. STATISTICKÉ JÁDRO (INTERVAL PREDIKCE + DIAGNOSTIKA DLE MELOUNA A MILITKÉHO, 2004) ---
def spocitej_model_z_dat(x, y):
    n = len(x)
    if n < 3:
        return None, "Pro výpočet statistického intervalu predikce jsou potřeba alespoň 3 aktivní zkoušky."
    sxx = float(np.sum((x - np.mean(x)) ** 2))
    if sxx <= 1e-12:
        return None, "Všechny aktivní zkoušky mají totožnou hodnotu Kb – regresi nelze určit."

    b1, b2, r_value, p_value, _ = linregress(x, y)
    y_pred = b1 * x + b2
    residuals = y - y_pred
    rsc = float(np.sum(residuals ** 2))           # Reziduální součet čtverců (RSC)
    sigma_hat = float(np.sqrt(rsc / (n - 2)))     # Odhad směrodatné odchylky reziduí σ̂ (n - 2 st. volnosti)
    rmse = float(np.sqrt(rsc / n))                # RMSE pro porovnání

    model = {
        "metodika": "CZ_Hybrid_PI",
        "b1": float(b1),
        "b2": float(b2),
        "r": float(r_value),
        "r2": float(r_value ** 2),
        "p_value": float(p_value),
        "n": int(n),
        "sigma_hat": sigma_hat,
        "rmse": rmse,
        "x_mean": float(np.mean(x)),
        "sxx": sxx,
        "kb_min": float(np.min(x)),
        "kb_max": float(np.max(x)),
    }
    return model, None

def predikuj_s_intervalem(kb_vals, model, conf_level):
    """
    Vrací bodovou predikci Ê_def,2(Kb) a jednostranné meze predikce E_def,2,D(Kb) / E_def,2,H(Kb)
    pro jednotlivé nové pozorování na hladině spolehlivosti 1 - α = conf_level (např. 0.90 nebo 0.95).
    """
    kb = np.asarray(kb_vals, dtype=float)
    df_deg = model["n"] - 2
    t_crit = float(student_t.ppf(conf_level, df_deg))  # Kvantil t_{1-α}(n - 2)

    y_pred = model["b1"] * kb + model["b2"]
    sigma_pred = model["sigma_hat"] * np.sqrt(1.0 + (1.0 / model["n"]) + ((kb - model["x_mean"]) ** 2) / model["sxx"])
    margin = t_crit * sigma_pred

    y_D = y_pred - margin  # Dolní mez predikce E_def,2,D(Kb)
    y_H = y_pred + margin  # Horní mez predikce E_def,2,H(Kb)
    return y_pred, y_D, y_H, margin, t_crit

def najdi_cilove_kb(target_e, model, conf_level):
    """Vypočte nominální Kb (střed regrese) a bezpečné cílové Kb (dolní mez predikce E_def,2,D = target_e)."""
    if model["b1"] <= 0:
        return None, None

    kb_nom = (target_e - model["b2"]) / model["b1"]
    kb_grid = np.linspace(max(0.0, kb_nom), max(0.0, kb_nom) + max(60.0, 5.0 * (model["kb_max"] - model["kb_min"] + 10.0)), 4000)
    _, y_D, _, _, _ = predikuj_s_intervalem(kb_grid, model, conf_level)
    idx_ok = np.where(y_D >= target_e)[0]
    kb_safe = float(kb_grid[idx_ok[0]]) if len(idx_ok) > 0 else None
    return float(kb_nom), kb_safe

def vyhodnot_konvergenci_pojezdu(df_grid):
    """
    Orientační kontrola konvergence hutnění (přírůstek < 5 % na 1 reálný pojezd).
    Tuhost Kb bere pouze z pojezdů vpřed, ale normalizuje přes skutečný počet pojezdů delta_passes (včetně couvání).
    """
    n_total = len(df_grid)
    df_paired = df_grid.dropna(subset=['kb_prev', 'delta_passes'])
    df_paired = df_paired[df_paired['delta_passes'] > 0]
    paired_pct = float(100.0 * len(df_paired) / n_total) if n_total > 0 else 0.0
    trailing_rev_pct = float(100.0 * (df_grid['trailing_rev_passes'] > 0).mean()) if n_total > 0 else 0.0

    if len(df_paired) > 0 and float(df_paired['kb_prev'].mean()) > 0:
        mean_last = float(df_paired['kb'].mean())
        mean_prev = float(df_paired['kb_prev'].mean())
        avg_delta = float(df_paired['delta_passes'].mean())
        pct_raw = ((mean_last - mean_prev) / mean_prev) * 100.0
        ratio = mean_last / mean_prev
        if ratio > 0 and avg_delta > 0:
            pct_per_pass = ((ratio ** (1.0 / avg_delta)) - 1.0) * 100.0
        else:
            pct_per_pass = pct_raw / max(avg_delta, 1.0)
        return {
            "available": True,
            "ok": pct_per_pass < 5.0,
            "pct_per_pass": pct_per_pass,
            "pct_raw": pct_raw,
            "avg_delta_passes": avg_delta,
            "mean_last": mean_last,
            "mean_prev": mean_prev,
            "paired_pct": paired_pct,
            "trailing_rev_pct": trailing_rev_pct,
        }

    return {
        "available": False,
        "ok": None,
        "pct_per_pass": None,
        "pct_raw": None,
        "avg_delta_passes": None,
        "mean_last": None,
        "mean_prev": None,
        "paired_pct": paired_pct,
        "trailing_rev_pct": trailing_rev_pct,
    }

def odhadni_rozmery_useku(df_grid, grid_size, avg_lat):
    """Odhadne délku a šířku úseku v metrech pomocí hlavních os (PCA) nezávisle na azimutu."""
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

def klasifikuj_zonu_kb(val_kb, t1, t2):
    """Klasifikace do tří rovnoměrných třetin efektivního rozsahu Kb (5.–95. percentil plochy)."""
    if val_kb <= t1:
        return "Nízké (○)"
    elif val_kb <= t2:
        return "Střední (◇)"
    return "Vysoké (△)"

def zobraz_kontrolu_provozu(diag, target_speed_kmh, speed_tol_kmh, vib_tol_pct, vib_trim_s, col_jump, jump_thresh, aktivni_filtr):
    """Přehledný diagnostický blok kvality strojních dat (čas, krok záznamu, rychlost, vibrace, odskok)."""
    if not diag:
        return

    with st.expander("🛡️ Kontrola provozních parametrů stroje a kvality dat", expanded=(diag["n_warnings"] > 0)):
        radky = [
            {
                "Kontrolní parametr": "1. Časový rozsah (stálost vlhkosti – 1 den)",
                "Limit / Cíl": "1 kalendářní den",
                "Naměřeno v datech": f"{diag['n_days']} den/dnů ({diag['span_hours']:.1f} h)",
                "Stav": "✅ OK" if diag["n_days"] <= 1 else "⚠️ Vícedenní data (riziko změny vlhkosti)"
            },
            {
                "Kontrolní parametr": "2. Prostorový krok záznamu (ČSN P CEN/TS 17006)",
                "Limit / Cíl": "≤ 0,50 m",
                "Naměřeno v datech": f"medián {diag['median_step_m']:.2f} m (Ø {diag['mean_step_m']:.2f} m)",
                "Stav": "✅ OK" if diag["median_step_m"] <= 0.50 else "⚠️ Nad limitem normy (0,50 m)"
            },
            {
                "Kontrolní parametr": "3. Stálost pojezdové rychlosti",
                "Limit / Cíl": f"{target_speed_kmh:.1f} ± {speed_tol_kmh:.1f} km/h",
                "Naměřeno v datech": f"Ø {diag['speed_mean']:.2f} ± {diag['speed_std']:.2f} km/h ({diag['pct_speed_out']:.1f} % mimo)",
                "Stav": "✅ OK" if diag["pct_speed_out"] <= 10.0 else f"⚠️ {diag['pct_speed_out']:.1f} % mimo toleranci"
            },
            {
                "Kontrolní parametr": "4. Stálost vibrace (amplituda / frekvence)",
                "Limit / Cíl": f"medián ± {vib_tol_pct:.0f} %",
                "Naměřeno v datech": f"med. {diag['vib_median']:.2f} ({diag['pct_vib_out']:.1f} % mimo; náběh/doběh {diag['pct_vib_edge']:.1f} %)",
                "Stav": "✅ OK" if diag["pct_vib_out"] <= 5.0 else f"⚠️ Kolísání vibrace ({diag['pct_vib_out']:.1f} %)"
            },
            {
                "Kontrolní parametr": "5. Detekce dvojitého odskoku (RMV / Jump)",
                "Limit / Cíl": f"≤ {jump_thresh:.1f}" if col_jump is not None else "Sloupec není v CSV",
                "Naměřeno v datech": (
                    f"{diag['pct_jump']:.1f} % záznamů nad prahem (max {diag['jump_max']:.1f})"
                    if col_jump is not None else "Chybí sloupec – nutno ověřit provozně"
                ),
                "Stav": (
                    "⚠️ Není v datech" if col_jump is None
                    else ("✅ Bez odskoku" if diag["pct_jump"] <= 1.0 else f"❌ Detekován odskok ({diag['pct_jump']:.1f} %)")
                )
            },
        ]
        st.dataframe(pd.DataFrame(radky), hide_index=True, use_container_width=True)

        if aktivni_filtr:
            st.info(
                f"**Aktivní provozní filtrace ZAPNUTA:** Odfiltrováno **{diag['n_removed']}** z {diag['n_vib_total']} "
                f"vibračních záznamů (**{diag['pct_removed']:.1f} %**) – rychlost mimo toleranci, nestabilní vibrace, "
                f"ořez náběhu/doběhu ({vib_trim_s:.1f} s) a případný dvojitý odskok."
            )
        else:
            st.caption(
                "Aktivní provozní filtrace je vypnuta (režim čisté diagnostiky – data procházejí pouze základním filtrem stání a vibrace). "
                "V bočním panelu ji lze zapnout pro automatické vyřazení nestabilních úseků."
            )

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

@st.cache_data(show_spinner="Počítám geodetickou kinematiku a provozní diagnostiku...")
def zpracuj_geodata(
    df_raw, col_lat, col_lon, col_stiff, col_vib, col_time, col_speed, col_dir,
    offset_fwd, offset_right, min_speed_kmh, roller_width,
    target_speed_kmh=3.4, speed_tol_kmh=1.0, vib_tol_pct=10.0, vib_trim_s=0.0,
    col_jump=None, jump_thresh=0.5, aktivni_filtr_provozu=False
):
    df = df_raw.copy()
    for col in [col_lat, col_lon, col_stiff, col_vib]:
        if col is not None and col in df.columns:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '.'), errors='coerce')

    if col_jump is not None and col_jump in df.columns:
        df['_jump_val'] = pd.to_numeric(df[col_jump].astype(str).str.replace(',', '.'), errors='coerce')
    else:
        df['_jump_val'] = np.nan

    df['parsed_time'] = pd.to_datetime(df[col_time].astype(str).str.replace(' GMT', ''), utc=True, format='mixed', errors='coerce')
    df = df.dropna(subset=[col_lat, col_lon, 'parsed_time']).sort_values('parsed_time').reset_index(drop=True)
    if len(df) < 5:
        return pd.DataFrame(), {}

    geod = Geod(ellps="WGS84")
    df['smooth_lon'] = df[col_lon].rolling(5, min_periods=1, center=True).mean()
    df['smooth_lat'] = df[col_lat].rolling(5, min_periods=1, center=True).mean()

    step = 2
    fwd_az, _, _ = geod.inv(df['smooth_lon'].shift(step).bfill().values, df['smooth_lat'].shift(step).bfill().values, df['smooth_lon'].values, df['smooth_lat'].values)
    df['heading'] = fwd_az % 360

    if col_dir is not None and col_dir in df.columns:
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

    vib_vals_all = pd.to_numeric(df[col_vib].astype(str).str.replace(',', '.'), errors='coerce').fillna(0.0)
    df['vib_val'] = vib_vals_all
    df['is_vibrating'] = vib_vals_all > 0.1

    # Detekce okrajů vibračních sekvencí (náběh / doběh vibrace)
    new_seg = (df['is_vibrating'] != df['is_vibrating'].shift()).fillna(True) | (df['dt'] > 5.0)
    df['_vib_seg'] = new_seg.cumsum()
    seg_t0 = df.groupby('_vib_seg')['parsed_time'].transform('min')
    seg_t1 = df.groupby('_vib_seg')['parsed_time'].transform('max')
    t_from_start = (df['parsed_time'] - seg_t0).dt.total_seconds()
    t_to_end = (seg_t1 - df['parsed_time']).dt.total_seconds()
    df['is_vib_edge'] = df['is_vibrating'] & ((t_from_start < vib_trim_s) | (t_to_end < vib_trim_s)) if vib_trim_s > 0 else False

    # Základní filtr: rychlost nad stáním a zapnutá vibrace (vpřed i vzad)
    df_valid = df[df['speed_kmh'] >= min_speed_kmh].copy()
    df_vib = df_valid[df_valid['is_vibrating'] == True].copy()

    if df_vib.empty:
        return pd.DataFrame(), {}

    # Výpočet provozní diagnostiky nad vibračními daty
    n_vib_total = len(df_vib)
    n_days = int(df_vib['parsed_time'].dt.date.nunique())
    span_hours = float((df_vib['parsed_time'].max() - df_vib['parsed_time'].min()).total_seconds() / 3600.0)

    _, _, dist_raw_vib = geod.inv(
        df_vib['drum_lon'].shift().bfill().values, df_vib['drum_lat'].shift().bfill().values,
        df_vib['drum_lon'].values, df_vib['drum_lat'].values
    )
    dt_vib = df_vib['parsed_time'].diff().dt.total_seconds().fillna(999.0)
    cont_steps = dist_raw_vib[(dt_vib > 0.05) & (dt_vib <= 5.0)]
    median_step_m = float(np.median(cont_steps)) if len(cont_steps) > 0 else 0.0
    mean_step_m = float(np.mean(cont_steps)) if len(cont_steps) > 0 else 0.0

    speed_mean = float(df_vib['speed_kmh'].mean())
    speed_std = float(df_vib['speed_kmh'].std(ddof=0))
    speed_out_mask = (df_vib['speed_kmh'] - target_speed_kmh).abs() > speed_tol_kmh
    pct_speed_out = float(100.0 * speed_out_mask.mean())

    vib_median = float(df_vib['vib_val'].median())
    if vib_median > 0:
        vib_out_mask = (df_vib['vib_val'] - vib_median).abs() > (vib_tol_pct / 100.0) * vib_median
    else:
        vib_out_mask = pd.Series(False, index=df_vib.index)
    pct_vib_out = float(100.0 * vib_out_mask.mean())
    pct_vib_edge = float(100.0 * df_vib['is_vib_edge'].mean())

    if col_jump is not None and col_jump in df.columns:
        jump_mask = df_vib['_jump_val'].fillna(0.0) > jump_thresh
        pct_jump = float(100.0 * jump_mask.mean())
        jump_max = float(df_vib['_jump_val'].max()) if df_vib['_jump_val'].notna().any() else 0.0
    else:
        jump_mask = pd.Series(False, index=df_vib.index)
        pct_jump = 0.0
        jump_max = 0.0

    # Volitelná aktivní filtrace provozních anomálií
    if aktivni_filtr_provozu:
        keep_mask = (~speed_out_mask) & (~vib_out_mask) & (~df_vib['is_vib_edge']) & (~jump_mask)
        n_removed = int((~keep_mask).sum())
        df_vib = df_vib[keep_mask].copy()
    else:
        n_removed = 0

    n_warnings = (
        int(n_days > 1)
        + int(median_step_m > 0.50)
        + int(pct_speed_out > 10.0)
        + int(pct_vib_out > 5.0)
        + int(col_jump is not None and pct_jump > 1.0)
    )

    diag = {
        "n_vib_total": n_vib_total,
        "n_removed": n_removed,
        "pct_removed": float(100.0 * n_removed / n_vib_total) if n_vib_total > 0 else 0.0,
        "n_days": n_days,
        "span_hours": span_hours,
        "median_step_m": median_step_m,
        "mean_step_m": mean_step_m,
        "speed_mean": speed_mean,
        "speed_std": speed_std,
        "pct_speed_out": pct_speed_out,
        "vib_median": vib_median,
        "pct_vib_out": pct_vib_out,
        "pct_vib_edge": pct_vib_edge,
        "pct_jump": pct_jump,
        "jump_max": jump_max,
        "n_warnings": n_warnings,
    }

    if not df_vib.empty:
        _, _, dist_valid = geod.inv(df_vib['drum_lon'].shift().bfill().values, df_vib['drum_lat'].shift().bfill().values, df_vib['drum_lon'].values, df_vib['drum_lat'].values)
        df_vib['step_dist'] = np.clip(dist_valid, 0.1, 10.0)

        c1x, c1y, c2x, c2y, c3x, c3y, c4x, c4y = vytvor_geometrii_pasu(df_vib, roller_width)
        df_vib['c1x'], df_vib['c1y'] = c1x, c1y
        df_vib['c2x'], df_vib['c2y'] = c2x, c2y
        df_vib['c3x'], df_vib['c3y'] = c3x, c3y
        df_vib['c4x'], df_vib['c4y'] = c4x, c4y

    return df_vib, diag

# --- 5. EXAKTNÍ RASTERIZACE PŘES MATPLOTLIB PATH (DVOUVRSTVÁ HISTORIE POJEZDŮ) ---
@st.cache_data(show_spinner="Rasterizuji polygony (tuhost z pojezdů vpřed, evidence ze všech pojezdů)...")
def rasterizuj_do_mrizky(df, grid_size, avg_lat, col_stiff, min_pass_gap_s=30.0):
    if df.empty:
        return pd.DataFrame()

    df_work = df[['c1x', 'c1y', 'c2x', 'c2y', 'c3x', 'c3y', 'c4x', 'c4y', col_stiff, 'parsed_time', 'is_reverse']].copy()
    df_work.columns = ['c1x', 'c1y', 'c2x', 'c2y', 'c3x', 'c3y', 'c4x', 'c4y', 'kb', 'time', 'is_reverse']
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

    # Detekce jednotlivých reálných pojezdů v buňce (nová buňka | odstup > min_pass_gap_s | změna směru vpřed/vzad)
    df_raster = df_raster.sort_values(['grid_x_m', 'grid_y_m', 'time']).reset_index(drop=True)
    same_cell = (
        (df_raster['grid_x_m'] == df_raster['grid_x_m'].shift()) &
        (df_raster['grid_y_m'] == df_raster['grid_y_m'].shift())
    )
    dt_sec = df_raster['time'].diff().dt.total_seconds().fillna(0.0)
    dir_changed = (df_raster['is_reverse'] != df_raster['is_reverse'].shift()).fillna(False)
    df_raster['pass_seq'] = ((~same_cell) | (dt_sec > min_pass_gap_s) | dir_changed).cumsum()

    df_passes = df_raster.groupby('pass_seq', as_index=False).agg(
        grid_x_m=('grid_x_m', 'first'),
        grid_y_m=('grid_y_m', 'first'),
        kb=('kb', 'last'),
        time=('time', 'last'),
        is_reverse=('is_reverse', 'first')
    )

    df_passes['pass_idx'] = df_passes.groupby(['grid_x_m', 'grid_y_m']).cumcount() + 1
    cell_totals = df_passes.groupby(['grid_x_m', 'grid_y_m'], as_index=False).agg(
        pass_count_total=('pass_idx', 'max'),
        rev_pass_count=('is_reverse', 'sum')
    )

    # Měřicí vrstva tuhosti: výhradně vibrační pojezdy VPŘED s platným Kb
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

    df_final['delta_passes'] = df_final['last_fwd_pass_idx'] - df_final['prev_fwd_pass_idx']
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
        col_stiff = st.selectbox("Tuhost (Kb)", df_raw.columns, index=df_raw.columns.get_loc(najdi_vychozi_sloupec(df_raw.columns, ['stiff', 'kb', 'cmv'])))
        default_dir = najdi_vychozi_sloupec(df_raw.columns, ['dir', 'smer', 'state'], fallback_first=False)
        col_dir = st.selectbox("Směr (Driving State)", [None] + list(df_raw.columns), index=list(df_raw.columns).index(default_dir) + 1 if default_dir else 0)
        col_vib = st.selectbox("Vibrace (amplituda / frekvence)", df_raw.columns, index=df_raw.columns.get_loc(najdi_vychozi_sloupec(df_raw.columns, ['amp', 'freq', 'vib'])))
        col_speed = st.selectbox("Rychlost", ["Vypočítat z GPS"] + list(df_raw.columns), index=0)
        default_jump = najdi_vychozi_sloupec(df_raw.columns, ['rmv', 'jump', 'bounce', 'odskok'], fallback_first=False)
        col_jump = st.selectbox(
            "Dvojitý odskok – RMV / Jump (nepovinné)", [None] + list(df_raw.columns),
            index=list(df_raw.columns).index(default_jump) + 1 if default_jump else 0,
            help="Pokud CSV obsahuje sloupec odskoku běhounu (např. RMV nebo Jump), lze jej diagnostikovat a vyřadit."
        )

        st.header("📐 3. Stroj a Rastrování")
        offset_fwd = st.number_input("Posun antény podélně (m)", value=2.80, step=0.05)
        offset_right = st.number_input("Posun antény příčně (m)", value=0.26, step=0.01)
        roller_width = st.number_input("Šířka běhounu (m)", value=2.13, step=0.01)
        grid_size = st.slider("Přesnost Mřížky (m)", 0.2, 1.0, 0.5, 0.1)
        min_speed_kmh = st.number_input("Filtr stání (km/h)", value=0.5, step=0.1)
        min_pass_gap_s = st.number_input(
            "Min. odstup pojezdů téhož směru (s)", value=30.0, min_value=5.0, step=5.0,
            help="Nový pojezd v buňce vzniká při změně směru (vpřed/vzad) nebo po návratu za tento časový odstup."
        )

        with st.expander("🛡️ Kontrola provozních parametrů"):
            target_speed_kmh = st.number_input("Cílová rychlost válce (km/h)", value=3.4, min_value=0.5, max_value=10.0, step=0.2)
            speed_tol_kmh = st.number_input("Tolerance rychlosti (± km/h)", value=1.0, min_value=0.2, max_value=5.0, step=0.2)
            vib_tol_pct = st.number_input("Tolerance vibrace oproti mediánu (± %)", value=10.0, min_value=2.0, max_value=50.0, step=2.0)
            vib_trim_s = st.number_input(
                "Ořez náběhu / doběhu vibrace (s)", value=0.0, min_value=0.0, max_value=10.0, step=0.5,
                help="Vyloučí prvních a posledních X sekund každé vibrační sekvence (při zapnuté aktivní filtraci)."
            )
            jump_thresh = st.number_input("Práh dvojitého odskoku (RMV / Jump)", value=0.5, min_value=0.0, step=0.5)
            aktivni_filtr_provozu = st.checkbox(
                "Aktivně odfiltrovat nestabilní úseky a odskok", value=False,
                help="Vypnuto = pouze diagnostika v přehledu. Zapnuto = záznamy mimo toleranci rychlosti/vibrace, náběh a odskok se vyřadí před rasterizací."
            )

        st.header("📍 4. Kalibrace a Požadavky")
        cal_mode = st.radio(
            "Režim modelu",
            ["Nová kalibrace (CSV zkoušek)", "Načíst hotovou kalibraci (JSON)"]
        )

        typ_zkousky = st.selectbox(
            "Referenční počet zkoušek",
            ["Statická SZZ – Edef,2 (dop. min. 9)", "Rázová RZZ – Evd (dop. min. 36)"]
        )
        min_pocet_zkousek = 9 if typ_zkousky.startswith("Statická") else 36

        target_min_e = st.number_input("Cílový požadavek Edef,2 (MPa)", value=45.0, step=5.0)
        conf_pct = st.slider(
            "Spolehlivost predikce 1 − α – jednostranná (%)", 80, 95, 90, 1,
            help="Určuje šířku modrého pásma nejistoty přes kvantil t₁₋α(n − 2). Výchozí 90 % (lze nastavit až 95 % pro přísnější posouzení)."
        )
        conf_level = conf_pct / 100.0
        polomer_okoli = st.number_input("Poloměr pro průměr Kb (m)", value=0.5, step=0.1)

        st.markdown("**Orientační vrstva homogenity (volitelná):**")
        zobrazit_fialovou = st.checkbox(
            "Zvýraznit vysokou tuhost (fialová)", value=False,
            help="Volitelná informativní vrstva (vhodná zejména pro dálniční násypy a přechodové oblasti). Nepřekrývá modrou ani červenou zónu."
        )
        fialova_rezim = "Nad rozsahem kalibrace (> Kb_max)"
        fialova_nasobek = 1.5
        if zobrazit_fialovou:
            fialova_rezim = st.selectbox(
                "Práh vysoké tuhosti",
                ["Nad rozsahem kalibrace (> Kb_max)", "Násobek nominálního Kb (inspirováno RVS)"]
            )
            if fialova_rezim.startswith("Násobek"):
                fialova_nasobek = st.number_input("Násobek nominálního Kb", value=1.5, min_value=1.1, max_value=3.0, step=0.1)

        if cal_mode == "Nová kalibrace (CSV zkoušek)":
            uploaded_zkousky = st.file_uploader("Nahrát CSV se zkouškami Edef,2", type=['csv'])
            if uploaded_zkousky is not None:
                try:
                    df_zk, err = nacti_zkousky_csv(uploaded_zkousky)
                    if err:
                        st.error(err)
                    else:
                        df_zkousky = df_zk
                        st.success(f"Načteno {len(df_zkousky)} zkoušek Edef,2.")
                except Exception as e:
                    st.error(f"Chyba: {e}")
        else:
            uploaded_model = st.file_uploader("Nahrát kalibrační soubor (.json)", type=['json'])
            if uploaded_model is not None:
                try:
                    raw_loaded = json.loads(uploaded_model.getvalue().decode("utf-8"))
                    loaded_model = normalizuj_nacteny_model(raw_loaded)
                    req_keys = {"b1", "b2", "r2", "p_value", "n", "sigma_hat", "x_mean", "sxx", "kb_min", "kb_max"}
                    if loaded_model.get("metodika") == "RVS_2005":
                        st.error("Tento JSON patří čistě rakouské verzi (regrese MV = f(Ei)). Nahrajte JSON z prediktoru Edef,2 = f(Kb).")
                        loaded_model = None
                    elif not req_keys.issubset(loaded_model.keys()):
                        st.error("JSON neobsahuje všechny požadované statistické parametry kalibrace.")
                        loaded_model = None
                    else:
                        st.success(f"Načtena kalibrace: {loaded_model.get('nazev', 'Bez názvu')} (R² = {loaded_model['r2']:.3f})")
                except Exception as e:
                    st.error(f"Chyba při čtení JSON: {e}")

            uploaded_ov_zk = st.file_uploader("Ověřovací zkoušky TDS (nepovinné CSV)", type=['csv'])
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
    df_vib, diag_provozu = zpracuj_geodata(
        df_raw, col_lat, col_lon, col_stiff, col_vib, col_time, col_speed, col_dir,
        offset_fwd, offset_right, min_speed_kmh, roller_width,
        target_speed_kmh=target_speed_kmh, speed_tol_kmh=speed_tol_kmh,
        vib_tol_pct=vib_tol_pct, vib_trim_s=vib_trim_s,
        col_jump=col_jump, jump_thresh=jump_thresh,
        aktivni_filtr_provozu=aktivni_filtr_provozu
    )

    if not df_vib.empty:
        avg_lat = df_vib['drum_lat'].mean()
        df_final = rasterizuj_do_mrizky(df_vib, grid_size, avg_lat, col_stiff, min_pass_gap_s=min_pass_gap_s)

        if not df_final.empty:
            cos_corr = 1 / np.cos(np.radians(avg_lat))
            map_layout = dict(scaleanchor="x", scaleratio=cos_corr, tickformat=".7f", hoverformat=".7f")
            bins = 15

            delka_useku_m, sirka_useku_m = odhadni_rozmery_useku(df_final, grid_size, avg_lat)

            # Rovnoměrné třetiny efektivního rozsahu Kb (5.–95. percentil plochy) pro poctivou kontrolu pokrytí zón
            kb_p05, kb_p95 = np.nanpercentile(df_final['kb'], [5.0, 95.0])
            kb_t1 = kb_p05 + (kb_p95 - kb_p05) / 3.0
            kb_t2 = kb_p05 + 2.0 * (kb_p95 - kb_p05) / 3.0

            tab1, tab2, tab3, tab4 = st.tabs(["🗺️ 1. Mapa Válce (Kb)", "📈 2. Korelace & Model", "🚧 3. Heatmapa (Edef,2)", "🚦 4. Vyhodnocení"])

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
                            val_kb = float(df_final.loc[vzdal[in_radius].index, 'kb'].mean())
                            korelace_data.append({
                                'ID': row['ID'], 'Lat': row['Lat'], 'Lon': row['Lon'],
                                'Edef2': row['Edef2'], 'Kb': val_kb,
                                'Zóna Kb': klasifikuj_zonu_kb(val_kb, kb_t1, kb_t2),
                                'Aktivní': row['Aktivní']
                            })
                    else:
                        idx_min = vzdal.idxmin()
                        if vzdal[idx_min] < 5.0:
                            val_kb = float(df_final.loc[idx_min, 'kb'])
                            korelace_data.append({
                                'ID': row['ID'], 'Lat': row['Lat'], 'Lon': row['Lon'],
                                'Edef2': row['Edef2'], 'Kb': val_kb,
                                'Zóna Kb': klasifikuj_zonu_kb(val_kb, kb_t1, kb_t2),
                                'Aktivní': row['Aktivní']
                            })

            df_kor = pd.DataFrame(korelace_data)

            # --- TAB 1: SUROVÁ MAPA KB ---
            with tab1:
                st.subheader("Finální povrchová tuhost (Poslední vibrační pojezdy vpřed)")

                i1, i2, i3, i4 = st.columns(4)
                i1.metric("Odhadovaná délka úseku", f"{delka_useku_m:.1f} m", "Min. kalibrační délka 30 m", delta_color="off")
                i2.metric("Odhadovaná šířka úseku", f"{sirka_useku_m:.1f} m")
                i3.metric("Střední hodnota Kb (vpřed)", f"{df_final['kb'].mean():.1f} MN/m")
                i4.metric(
                    "Ø Počet pojezdů (celkem)",
                    f"{df_final['pass_count_total'].mean():.1f}×",
                    f"vpřed: {df_final['pass_count_fwd'].mean():.1f}× | max {int(df_final['pass_count_total'].max())}×",
                    delta_color="off"
                )

                zobraz_kontrolu_provozu(
                    diag_provozu, target_speed_kmh, speed_tol_kmh, vib_tol_pct,
                    vib_trim_s, col_jump, jump_thresh, aktivni_filtr_provozu
                )

                fig1 = go.Figure()
                zmin, zmax = kb_p05, kb_p95
                df_final['color_bin_kb'] = np.clip(np.floor((df_final['kb'] - zmin) / (zmax - zmin + 1e-9) * bins), 0, bins - 1)

                for b in range(bins):
                    df_bin = df_final[df_final['color_bin_kb'] == b]
                    val_center = zmin + (b + 0.5) * ((zmax - zmin) / bins)
                    trace = generuj_mrizku_trace(df_bin, grid_size, avg_lat, val_center, 'Turbo', zmin, zmax, f"Kb ~{val_center:.0f}")
                    if trace:
                        fig1.add_trace(trace)

                fig1.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(colorscale='Turbo', cmin=zmin, cmax=zmax, showscale=True, colorbar=dict(title="Kb [MN/m]")), showlegend=False, hoverinfo='none'))

                if not df_kor.empty:
                    fig1.add_trace(go.Scattergl(
                        x=df_kor['Lon'], y=df_kor['Lat'], mode='markers+text',
                        marker=dict(symbol='cross', size=12, color='white', line=dict(color='black', width=1)),
                        text=df_kor['ID'], textposition="top right", textfont=dict(color="black", size=12, weight="bold"),
                        hovertext=df_kor['Edef2'].astype(str) + " MPa (" + df_kor['Zóna Kb'] + ")", name="Zkoušky"
                    ))

                fig1.update_layout(yaxis=map_layout, height=700, margin=dict(l=0, r=0, t=0, b=0))
                fig1.update_xaxes(autorange="reversed")
                st.plotly_chart(fig1, use_container_width=True)

            # --- TAB 2: REGRESE A KALIBRAČNÍ MODEL ---
            active_model = None
            with tab2:
                if cal_mode == "Nová kalibrace (CSV zkoušek)":
                    if df_kor.empty:
                        st.info("Nahrajte CSV se zkouškami v bočním panelu pro výpočet kalibrace.")
                    else:
                        st.subheader("Kalibrační model: Válec (Kb) → Predikce Edef,2")
                        st.markdown(
                            f"**Správa zkoušek** *(zóny Kb podle třetin rozsahu plochy 5.–95. perc.: "
                            f"Nízké ≤ {kb_t1:.1f} | Střední {kb_t1:.1f}–{kb_t2:.1f} | Vysoké > {kb_t2:.1f} MN/m):*"
                        )
                        edited_kor = st.data_editor(df_kor, hide_index=True, use_container_width=True, disabled=['Zóna Kb'])
                        active_data = edited_kor[edited_kor['Aktivní'] == True].dropna(subset=['Kb', 'Edef2'])

                        model, err_msg = spocitej_model_z_dat(active_data['Kb'].values, active_data['Edef2'].values)
                        if err_msg:
                            st.warning(err_msg)
                        else:
                            active_model = model
                            kb_nom_t2, kb_safe_t2 = najdi_cilove_kb(target_min_e, active_model, conf_level)

                            # Kontrola náležitostí kalibračního pole (sladěno s Kap. 9.3)
                            zony_pocty = active_data['Zóna Kb'].value_counts()
                            n_low = int(zony_pocty.get("Nízké (○)", 0))
                            n_med = int(zony_pocty.get("Střední (◇)", 0))
                            n_high = int(zony_pocty.get("Vysoké (△)", 0))

                            k1, k2, k3, k4 = st.columns(4)
                            k1.metric(
                                f"Počet zkoušek n (dop. ≥ {min_pocet_zkousek})",
                                f"{active_model['n']} ks",
                                "Splněno" if active_model['n'] >= min_pocet_zkousek else f"Chybí {min_pocet_zkousek - active_model['n']} ks",
                                delta_color="normal" if active_model['n'] >= min_pocet_zkousek else "inverse"
                            )
                            k2.metric(
                                "Pokrytí zón Kb (○ / ◇ / △)",
                                f"{n_low} / {n_med} / {n_high}",
                                "Všechny 3 zóny pokryty" if (n_low > 0 and n_med > 0 and n_high > 0) else "Chybí některá zóna rozsahu",
                                delta_color="normal" if (n_low > 0 and n_med > 0 and n_high > 0) else "inverse"
                            )
                            k3.metric(
                                "Délka zkušebního pole (min. 30 m)",
                                f"{delka_useku_m:.1f} m",
                                "OK" if delka_useku_m >= 30.0 else "Pod minimem 30 m",
                                delta_color="normal" if delka_useku_m >= 30.0 else "inverse"
                            )
                            k4.metric(
                                "Cílové Kb do kabiny",
                                f"≥ {kb_safe_t2:.1f}" if kb_safe_t2 is not None else "—",
                                f"Nominální střed: {kb_nom_t2:.1f} MN/m" if kb_nom_t2 is not None else "",
                                delta_color="off"
                            )

                            if diag_provozu.get("n_days", 1) > 1:
                                st.warning(
                                    f"Kalibrační data z válce pocházejí z **{diag_provozu['n_days']} dnů** ({diag_provozu['span_hours']:.1f} h). "
                                    f"Pro vyloučení vlivu změny vlhkosti je doporučeno provést kalibraci v jediném dni."
                                )

                            # Hodnocení kvality dle třístupňové metodiky (Kap. 9.3)
                            if active_model["b1"] <= 0:
                                st.error(f"Záporný nebo nulový sklon regrese (b₁ = {active_model['b1']:.3f}) – nelze užít pro hodnocení únosnosti!")
                            elif active_model["r2"] >= 0.70 and active_model["p_value"] < 0.05:
                                st.success("**Stupeň 2 – Pokročilá kalibrace (R² ≥ 0,70):** Vhodné pro řízení cílovou hodnotou Kb, cílenou kontrolu a vyšší redukci bodových zkoušek.")
                            elif active_model["r2"] >= 0.50 and active_model["p_value"] < 0.05:
                                st.info("**Stupeň 1 – Základní kalibrace (0,50 ≤ R² < 0,70):** Vhodné pro plošnou kontrolu homogenity, cílené ověřování v modrém pásmu a mírnější redukci zkoušek.")
                            else:
                                st.warning("**Kalibrace neúspěšná (R² < 0,50 nebo p ≥ 0,05):** Doporučeno kalibraci opakovat nebo užít CCC pouze pro evidenci počtu pojezdů / důkaz technologie.")

                            sign_b2 = "+" if active_model["b2"] >= 0 else "−"
                            st.markdown(
                                f"**Rovnice:** $\\hat{{E}}_{{\\text{{def}},2}}(Kb) = {active_model['b1']:.3f} \\cdot Kb {sign_b2} {abs(active_model['b2']):.2f}$ "
                                f"*(b₁ = {active_model['b1']:.3f}, b₂ = {active_model['b2']:.2f})* &nbsp;|&nbsp; "
                                f"**$R^2$:** `{active_model['r2']:.3f}` *($r = {active_model['r']:.3f}$)* &nbsp;|&nbsp; "
                                f"**$p$-hodnota:** `{active_model['p_value']:.4f}` &nbsp;|&nbsp; "
                                f"**Směrodatná odchylka reziduí $\\hat{{\\sigma}}$ ($n - 2 = {active_model['n'] - 2}$):** `±{active_model['sigma_hat']:.2f} MPa` "
                                f"*(RMSE: ±{active_model['rmse']:.2f} MPa)*"
                            )

                            # Graf s křivkou intervalu predikce a rozlišením 3 zón Kb
                            x_vals = active_data['Kb'].values
                            x_hi_plot = x_vals.max() * 1.15
                            if kb_safe_t2 is not None and kb_safe_t2 <= x_vals.max() * 1.5:
                                x_hi_plot = max(x_hi_plot, kb_safe_t2 * 1.08)
                            x_curve = np.linspace(max(0.0, x_vals.min() * 0.85), x_hi_plot, 120)
                            y_c, y_D_c, y_H_c, _, t_crit = predikuj_s_intervalem(x_curve, active_model, conf_level)

                            fig2 = go.Figure()
                            fig2.add_trace(go.Scatter(
                                x=np.concatenate([x_curve, x_curve[::-1]]),
                                y=np.concatenate([y_H_c, y_D_c[::-1]]),
                                fill='toself', fillcolor='rgba(59, 130, 246, 0.18)',
                                line=dict(color='rgba(59, 130, 246, 0.4)', dash='dot'),
                                name=f'Meze predikce Edef,2,D/H (1−α = {conf_pct} %, t₁₋α(n−2) = {t_crit:.2f})'
                            ))
                            fig2.add_trace(go.Scatter(x=x_curve, y=y_c, mode='lines', name='Kalibrační přímka Êdef,2(Kb)', line=dict(color='#16a34a', width=2.5)))

                            symbol_map = {
                                "Nízké (○)": ("circle", "#ef4444"),
                                "Střední (◇)": ("diamond", "#f59e0b"),
                                "Vysoké (△)": ("triangle-up", "#2563eb")
                            }
                            for zona, (sym, clr) in symbol_map.items():
                                sub = active_data[active_data['Zóna Kb'] == zona]
                                if not sub.empty:
                                    fig2.add_trace(go.Scatter(
                                        x=sub['Kb'], y=sub['Edef2'], mode='markers+text',
                                        name=f'Zkoušky – {zona}', text=sub['ID'], textposition="top center",
                                        marker=dict(size=12, color=clr, symbol=sym, line=dict(color='black', width=1))
                                    ))

                            inactive_data = edited_kor[edited_kor['Aktivní'] == False]
                            if not inactive_data.empty:
                                fig2.add_trace(go.Scatter(
                                    x=inactive_data['Kb'], y=inactive_data['Edef2'], mode='markers',
                                    name='Vyřazené', text=inactive_data['ID'],
                                    marker=dict(size=10, color='gray', symbol='x')
                                ))

                            fig2.add_hline(y=target_min_e, line_dash="dash", line_color="red", annotation_text=f"Požadavek {target_min_e:.0f} MPa")
                            if kb_nom_t2 is not None and kb_nom_t2 > 0:
                                fig2.add_vline(x=kb_nom_t2, line_dash="dot", line_color="#6b7280", annotation_text=f"Kb_nom ({kb_nom_t2:.1f})", annotation_position="bottom right")
                            if kb_safe_t2 is not None:
                                fig2.add_vline(x=kb_safe_t2, line_dash="dash", line_color="#16a34a", annotation_text=f"Kb_cíl ({kb_safe_t2:.1f})")

                            fig2.update_layout(xaxis_title="Hodnota válce Kb [MN/m]", yaxis_title="Naměřené Edef,2 [MPa]", height=540)
                            st.plotly_chart(fig2, use_container_width=True)

                            # Export hotové kalibrace do JSON
                            with st.expander("💾 Exportovat kalibraci pro přenos na reálný úsek (.json)"):
                                col_e1, col_e2 = st.columns(2)
                                cal_name = col_e1.text_input("Název kalibrace / úseku", value="SD_0_32_kalibrace")
                                cal_note = col_e2.text_input("Poznámka (materiál, skladba, stroj, vlhkost)", value="ŠD 0/32 (25 cm na 50 cm AZ), Ammann ARS 150 HX, a=0.96 mm, f=35 Hz")

                                export_payload = {
                                    **active_model,
                                    "nazev": cal_name,
                                    "poznamka": cal_note,
                                    "vytvoreno": datetime.now().strftime("%Y-%m-%d %H:%M"),
                                    "delka_kalibracniho_useku_m": round(delka_useku_m, 1),
                                    "pokryti_zon_kb": {"nizke": n_low, "stredni": n_med, "vysoke": n_high},
                                    "provozni_kontrola": {
                                        "n_days": diag_provozu.get("n_days"),
                                        "median_step_m": round(diag_provozu.get("median_step_m", 0.0), 3),
                                        "speed_mean_kmh": round(diag_provozu.get("speed_mean", 0.0), 2),
                                        "vib_median": round(diag_provozu.get("vib_median", 0.0), 3),
                                        "aktivni_filtr_provozu": aktivni_filtr_provozu,
                                    },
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
                                    label="⬇️ Stáhnout kalibrační model (.json)",
                                    data=json.dumps(export_payload, indent=2, ensure_ascii=False),
                                    file_name=f"{cal_name}.json",
                                    mime="application/json"
                                )
                else:
                    if loaded_model is None:
                        st.info("Nahrajte uložený kalibrační soubor `.json` v bočním panelu.")
                    else:
                        active_model = loaded_model
                        kb_nom_t2, kb_safe_t2 = najdi_cilove_kb(target_min_e, active_model, conf_level)

                        st.subheader(f"Načtený kalibrační model: {active_model.get('nazev', 'Bez názvu')}")
                        if active_model.get("poznamka"):
                            st.caption(f"Poznámka: {active_model['poznamka']} | Vytvořeno: {active_model.get('vytvoreno', '—')}")

                        # Kontrola shody nastavení stroje a provozního režimu oproti kalibraci
                        sp = active_model.get("stroj_parametry", {})
                        pk = active_model.get("provozni_kontrola", {})
                        diffs = []
                        if sp:
                            if abs(sp.get("offset_fwd", offset_fwd) - offset_fwd) > 1e-3:
                                diffs.append(f"podélný offset ({sp['offset_fwd']} m vs. {offset_fwd} m)")
                            if abs(sp.get("offset_right", offset_right) - offset_right) > 1e-3:
                                diffs.append(f"příčný offset ({sp['offset_right']} m vs. {offset_right} m)")
                            if abs(sp.get("roller_width", roller_width) - roller_width) > 1e-3:
                                diffs.append(f"šířka běhounu ({sp['roller_width']} m vs. {roller_width} m)")
                        if pk:
                            cal_spd = pk.get("speed_mean_kmh")
                            if cal_spd is not None and abs(cal_spd - diag_provozu.get("speed_mean", cal_spd)) > speed_tol_kmh:
                                diffs.append(f"rychlost stroje (kalibrace {cal_spd:.1f} vs. úsek {diag_provozu['speed_mean']:.1f} km/h)")
                            cal_vib = pk.get("vib_median")
                            cur_vib = diag_provozu.get("vib_median", 0.0)
                            if cal_vib and cal_vib > 0 and abs(cal_vib - cur_vib) > (vib_tol_pct / 100.0) * cal_vib:
                                diffs.append(f"režim vibrace (kalibrace {cal_vib:.2f} vs. úsek {cur_vib:.2f})")
                        if diffs:
                            st.warning("Nastavení nebo provozní režim stroje se liší od uložené kalibrace: " + ", ".join(diffs) + ".")

                        sign_b2 = "+" if active_model["b2"] >= 0 else "−"
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Kalibrační přímka (b₁·Kb + b₂)", f"{active_model['b1']:.2f}·Kb {sign_b2} {abs(active_model['b2']):.1f}")
                        c2.metric("R² (p-hodnota)", f"{active_model['r2']:.3f} (p={active_model['p_value']:.4f})")
                        c3.metric("Směr. odchylka reziduí σ̂", f"±{active_model['sigma_hat']:.2f} MPa (n={active_model['n']})")
                        c4.metric("Kalibrovaný rozsah Kb", f"{active_model['kb_min']:.1f} – {active_model['kb_max']:.1f}")

                        x_lo = min(active_model["kb_min"], float(df_final['kb'].quantile(0.05))) * 0.9
                        x_hi = max(active_model["kb_max"], float(df_final['kb'].quantile(0.95))) * 1.1
                        x_curve = np.linspace(max(0.0, x_lo), x_hi, 120)
                        y_c, y_D_c, y_H_c, _, t_crit = predikuj_s_intervalem(x_curve, active_model, conf_level)

                        fig2 = go.Figure()
                        fig2.add_trace(go.Scatter(
                            x=np.concatenate([x_curve, x_curve[::-1]]),
                            y=np.concatenate([y_H_c, y_D_c[::-1]]),
                            fill='toself', fillcolor='rgba(59, 130, 246, 0.18)',
                            line=dict(color='rgba(59, 130, 246, 0.4)', dash='dot'),
                            name=f'Meze predikce Edef,2,D/H (1−α = {conf_pct} %, t₁₋α(n−2) = {t_crit:.2f})'
                        ))
                        fig2.add_trace(go.Scatter(x=x_curve, y=y_c, mode='lines', name='Kalibrační přímka Êdef,2(Kb)', line=dict(color='#16a34a', width=2.5)))
                        if not df_kor.empty:
                            fig2.add_trace(go.Scatter(
                                x=df_kor['Kb'], y=df_kor['Edef2'], mode='markers+text',
                                name='Ověřovací zkoušky TDS', text=df_kor['ID'], textposition="top center",
                                marker=dict(size=11, color='orange', symbol='diamond', line=dict(color='black', width=1))
                            ))
                        fig2.add_hline(y=target_min_e, line_dash="dash", line_color="red", annotation_text=f"Požadavek {target_min_e:.0f} MPa")
                        if kb_nom_t2 is not None and kb_nom_t2 > 0:
                            fig2.add_vline(x=kb_nom_t2, line_dash="dot", line_color="#6b7280", annotation_text=f"Kb_nom ({kb_nom_t2:.1f})", annotation_position="bottom right")
                        if kb_safe_t2 is not None:
                            fig2.add_vline(x=kb_safe_t2, line_dash="dash", line_color="#16a34a", annotation_text=f"Kb_cíl ({kb_safe_t2:.1f})")
                        fig2.update_layout(xaxis_title="Hodnota válce Kb [MN/m]", yaxis_title="Predikované Edef,2 [MPa]", height=500)
                        st.plotly_chart(fig2, use_container_width=True)

            # Centrální výpočet predikce pro Tab 3 a Tab 4
            model_valid = active_model is not None and active_model["b1"] > 0
            if model_valid:
                y_pred, y_D, y_H, y_margin, t_crit_val = predikuj_s_intervalem(df_final['kb'].values, active_model, conf_level)
                df_final['Edef2_pred'] = y_pred
                df_final['Edef2_D'] = y_D
                df_final['Edef2_H'] = y_H
                df_final['Edef2_margin'] = y_margin

            # --- TAB 3: HEATMAPA EDEF,2 ---
            with tab3:
                if not model_valid:
                    st.info("Vytvořte nebo načtěte platný kalibrační model (s kladným sklonem b₁ > 0) v Tabu 2.")
                else:
                    st.subheader("Predikovaná Inženýrská Mapa (Heatmapa Êdef,2)")
                    fig3 = go.Figure()
                    emin = max(0.0, float(np.nanpercentile(df_final['Edef2_pred'], 5)))
                    emax = max(emin + 10.0, float(np.nanpercentile(df_final['Edef2_pred'], 95)))

                    df_final['color_bin_edef'] = np.clip(np.floor((df_final['Edef2_pred'] - emin) / (emax - emin + 1e-9) * bins), 0, bins - 1)
                    for b in range(bins):
                        df_bin = df_final[df_final['color_bin_edef'] == b]
                        val_center = emin + (b + 0.5) * ((emax - emin) / bins)
                        trace = generuj_mrizku_trace(df_bin, grid_size, avg_lat, val_center, 'Viridis', emin, emax, f"Edef,2 ~{val_center:.0f}")
                        if trace:
                            fig3.add_trace(trace)

                    fig3.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(colorscale='Viridis', cmin=emin, cmax=emax, showscale=True, colorbar=dict(title="Êdef,2 [MPa]")), showlegend=False, hoverinfo='none'))

                    if not df_kor.empty:
                        fig3.add_trace(go.Scattergl(
                            x=df_kor['Lon'], y=df_kor['Lat'], mode='markers+text',
                            marker=dict(symbol='cross', size=12, color='white', line=dict(color='black', width=1)),
                            text=df_kor['ID'], textposition="top right", textfont=dict(color="black", size=12, weight="bold"),
                            hovertext=df_kor['Edef2'].astype(str) + " MPa", name="Zkoušky"
                        ))

                    fig3.update_layout(yaxis=map_layout, height=700, margin=dict(l=0, r=0, t=0, b=0))
                    fig3.update_xaxes(autorange="reversed")
                    st.plotly_chart(fig3, use_container_width=True)
                    st.caption(
                        f"Škála nastavena na 5.–95. percentil predikovaného $\\hat{{E}}_{{\\text{{def}},2}}$ ({emin:.1f} – {emax:.1f} MPa). "
                        f"Odhad směrodatné odchylky reziduí $\\hat{{\\sigma}} = \\pm{active_model['sigma_hat']:.2f}$ MPa."
                    )

            # --- TAB 4: SEMAFOR (INTERVAL PREDIKCE + ORIENTAČNÍ HOMOGENITA A KONVERGENCE) ---
            with tab4:
                if not model_valid:
                    st.info("Vytvořte nebo načtěte platný kalibrační model (s kladným sklonem b₁ > 0) v Tabu 2.")
                else:
                    st.subheader(f"Semafor kvality: Jednostranný interval predikce (1 − α = {conf_pct} %)")

                    kb_nom, kb_safe = najdi_cilove_kb(target_min_e, active_model, conf_level)
                    conv = vyhodnot_konvergenci_pojezdu(df_final)

                    # Stanovení prahu volitelné orientační fialové vrstvy (vždy podmnožina zelené zóny)
                    kb_high_thresh = None
                    kb_high_label = ""
                    if zobrazit_fialovou:
                        if fialova_rezim.startswith("Násobek"):
                            if kb_nom is not None and kb_nom > 0:
                                kb_high_thresh = float(fialova_nasobek * kb_nom)
                                kb_high_label = f"{fialova_nasobek:.1f}× Kb_nom = {kb_high_thresh:.1f} MN/m"
                            else:
                                kb_high_thresh = float(active_model['kb_max'])
                                kb_high_label = f"Kb_max = {kb_high_thresh:.1f} MN/m (náhradní práh)"
                        else:
                            kb_high_thresh = float(active_model['kb_max'])
                            kb_high_label = f"nad kalibrací Kb_max = {kb_high_thresh:.1f} MN/m"

                    # Klasifikace na základě lokálních mezí predikce E_def,2,D a E_def,2,H každé buňky
                    df_green_all = df_final[df_final['Edef2_D'] > target_min_e]
                    df_red = df_final[df_final['Edef2_H'] < target_min_e]
                    df_blue = df_final[(df_final['Edef2_D'] <= target_min_e) & (df_final['Edef2_H'] >= target_min_e)]

                    if zobrazit_fialovou and kb_high_thresh is not None:
                        df_purple = df_green_all[df_green_all['kb'] > kb_high_thresh]
                        df_green = df_green_all[df_green_all['kb'] <= kb_high_thresh]
                    else:
                        df_purple = df_final.iloc[0:0]
                        df_green = df_green_all

                    cell_area = grid_size ** 2
                    total_cells = len(df_final)
                    total_area = total_cells * cell_area
                    pct_g = 100.0 * len(df_green) / total_cells
                    pct_p = 100.0 * len(df_purple) / total_cells
                    pct_ok_total = pct_g + pct_p
                    pct_b = 100.0 * len(df_blue) / total_cells
                    pct_r = 100.0 * len(df_red) / total_cells

                    if zobrazit_fialovou:
                        m1, m2, m3, m4, m5 = st.columns(5)
                        m1.metric("Hodnocená plocha", f"{total_area:.1f} m²", f"Vyhovuje celkem: {pct_ok_total:.1f} %", delta_color="off")
                        m2.metric("🟩 Vyhovuje (cílové)", f"{pct_g:.1f} %", f"{len(df_green)*cell_area:.1f} m²", delta_color="off")
                        m3.metric("🟪 Vyhovuje – vysoká tuhost", f"{pct_p:.1f} %", f"{len(df_purple)*cell_area:.1f} m² (orientační)", delta_color="off")
                        m4.metric("🟦 Pásmo nejistoty (TDS)", f"{pct_b:.1f} %", f"{len(df_blue)*cell_area:.1f} m²", delta_color="off")
                        m5.metric("🟥 Riziko nedohutnění", f"{pct_r:.1f} %", f"{len(df_red)*cell_area:.1f} m²", delta_color="off")
                    else:
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Hodnocená plocha", f"{total_area:.1f} m²")
                        m2.metric("🟩 Vyhovuje", f"{pct_g:.1f} %", f"{len(df_green)*cell_area:.1f} m²", delta_color="off")
                        m3.metric("🟦 Pásmo nejistoty (TDS)", f"{pct_b:.1f} %", f"{len(df_blue)*cell_area:.1f} m²", delta_color="off")
                        m4.metric("🟥 Riziko nedohutnění", f"{pct_r:.1f} %", f"{len(df_red)*cell_area:.1f} m²", delta_color="off")

                    # Orientační provozní diagnostika pojezdů a konvergence (dvouvrstvá kinematika vpřed/vzad)
                    o1, o2, o3 = st.columns(3)
                    if conv["available"]:
                        o1.metric(
                            "Konvergence hutnění (cíl < 5 % / pojezd)",
                            f"{conv['pct_per_pass']:+.2f} % / pojezd",
                            f"{'Stabilizováno' if conv['ok'] else 'Vrstva stále sedá'} (surově {conv['pct_raw']:+.1f} % za Ø {conv['avg_delta_passes']:.2f} pojezdů; {conv['paired_pct']:.0f} % plochy)",
                            delta_color="normal" if conv["ok"] else "inverse"
                        )
                    else:
                        o1.metric("Konvergence hutnění", "Nelze určit", "Chybí buňky s ≥ 2 pojezdy vpřed", delta_color="off")

                    o2.metric(
                        "Ø Počet vibračních pojezdů",
                        f"{df_final['pass_count_total'].mean():.1f}× celkem",
                        f"z toho měřicích vpřed: {df_final['pass_count_fwd'].mean():.1f}×",
                        delta_color="off"
                    )
                    o3.metric(
                        "Finální pojezd vzad po posledním měření",
                        f"{conv['trailing_rev_pct']:.1f} % plochy",
                        "Na straně bezpečnosti oproti mapě" if conv["trailing_rev_pct"] > 5.0 else "Poslední pojezd byl měřicí vpřed",
                        delta_color="off"
                    )

                    # Upozornění na extrapolaci mimo kalibrovaný rozsah Kb
                    extrap_mask = (df_final['kb'] < active_model['kb_min']) | (df_final['kb'] > active_model['kb_max'])
                    extrap_pct = 100.0 * extrap_mask.mean()
                    if extrap_pct > 5.0:
                        st.warning(
                            f"Pozor na extrapolaci: **{extrap_pct:.1f} %** plochy leží mimo kalibrovaný rozsah "
                            f"Kb ({active_model['kb_min']:.1f}–{active_model['kb_max']:.1f} MN/m). V těchto místech interval predikce přirozeně narůstá."
                        )

                    fig4 = go.Figure()
                    trace_green = generuj_mrizku_trace(df_green, grid_size, avg_lat, 'rgba(34, 197, 94, 0.9)', 'Turbo', 0, 1, f"Vyhovuje ({pct_g:.1f} %)")
                    trace_purple = generuj_mrizku_trace(df_purple, grid_size, avg_lat, 'rgba(147, 51, 234, 0.85)', 'Turbo', 0, 1, f"Vyhovuje – vysoká tuhost > {kb_high_thresh:.1f} ({pct_p:.1f} %)") if (zobrazit_fialovou and kb_high_thresh is not None) else None
                    trace_blue = generuj_mrizku_trace(df_blue, grid_size, avg_lat, 'rgba(59, 130, 246, 0.9)', 'Turbo', 0, 1, f"Nejistota – cílená SZZ ({pct_b:.1f} %)")
                    trace_red = generuj_mrizku_trace(df_red, grid_size, avg_lat, 'rgba(239, 68, 68, 0.9)', 'Turbo', 0, 1, f"Riziko – pod limitem ({pct_r:.1f} %)")

                    for tr in (trace_green, trace_purple, trace_blue, trace_red):
                        if tr:
                            tr.showlegend = True
                            fig4.add_trace(tr)

                    if not df_kor.empty:
                        fig4.add_trace(go.Scattergl(
                            x=df_kor['Lon'], y=df_kor['Lat'], mode='markers+text',
                            marker=dict(symbol='cross', size=12, color='white', line=dict(color='black', width=1)),
                            text=df_kor['ID'], textposition="top right", textfont=dict(color="black", size=12, weight="bold"),
                            hovertext=df_kor['Edef2'].astype(str) + " MPa", name="Zkoušky", showlegend=False
                        ))

                    fig4.update_layout(yaxis=map_layout, height=660, margin=dict(l=0, r=0, t=0, b=0), showlegend=True, legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01))
                    fig4.update_xaxes(autorange="reversed")
                    st.plotly_chart(fig4, use_container_width=True)

                    # Distribuční histogram Kb s cílovými prahy pro strojníka a TDS
                    fig_hist = go.Figure()
                    fig_hist.add_trace(go.Histogram(x=df_final['kb'], nbinsx=40, marker_color='#3b82f6', opacity=0.72, name='Rozdělení Kb (poslední pojezd vpřed)'))
                    if kb_nom is not None and kb_nom > 0:
                        fig_hist.add_vline(x=kb_nom, line_dash="dot", line_color="#6b7280", annotation_text=f"Kb_nom ({kb_nom:.1f})")
                    if kb_safe is not None:
                        fig_hist.add_vline(x=kb_safe, line_dash="dash", line_color="#16a34a", annotation_text=f"Kb_cíl ({kb_safe:.1f})")
                    if zobrazit_fialovou and kb_high_thresh is not None:
                        fig_hist.add_vline(x=kb_high_thresh, line_dash="dot", line_color="#7c3aed", annotation_text=f"Vysoká tuhost ({kb_high_thresh:.1f})")
                    fig_hist.add_vline(x=float(df_final['kb'].mean()), line_width=2, line_color="#111827", annotation_text=f"Průměr ({df_final['kb'].mean():.1f})", annotation_position="bottom right")
                    fig_hist.update_layout(title="Distribuce hodnot Kb na úseku oproti cílovým prahům", xaxis_title="Kb [MN/m]", yaxis_title="Počet buněk mřížky", height=300, margin=dict(l=20, r=20, t=40, b=30))
                    st.plotly_chart(fig_hist, use_container_width=True)

                    kb_info = f"Nominální $Kb$ pro {target_min_e:.0f} MPa = **{kb_nom:.1f} MN/m**"
                    if kb_safe is not None:
                        kb_info += f" &nbsp;|&nbsp; Bezpečná cílová hodnota do kabiny (**zelená zóna, $1 - \\alpha = {conf_pct}\\,\\%$**) = **≥ {kb_safe:.1f} MN/m**"

                    purple_desc = (
                        f"\n* 🟪 **Fialová (Orientační – vysoká tuhost > {kb_high_label}):** Podmnožina vyhovující plochy. "
                        f"Únosnost je splněna; slouží TDS k posouzení homogenity, tuhého podloží či rizika *double-jumpu*."
                    ) if (zobrazit_fialovou and kb_high_thresh is not None) else ""

                    st.markdown(
                        f"**Parametry vyhodnocení (Cíl = {target_min_e:.1f} MPa | $\\hat{{\\sigma}} = \\pm{active_model['sigma_hat']:.1f}$ MPa | "
                        f"$t_{{1-\\alpha}}(n - 2) = {t_crit_val:.2f}$ pro $1 - \\alpha = {conf_pct}\\,\\%$, $n - 2 = {active_model['n'] - 2}$):**\n"
                        f"* {kb_info}\n"
                        f"* 🟩 **Zelená (Vyhovuje):** Dolní mez predikce buňky $E_{{\\text{{def}},2,\\text{{D}}}} > {target_min_e:.1f}$ MPa ({conf_pct}% jednostranná statistická spolehlivost splnění limitu)."
                        f"{purple_desc}\n"
                        f"* 🟦 **Modrá (Pásmo nejistoty):** Požadavek {target_min_e:.1f} MPa leží mezi mezemi $E_{{\\text{{def}},2,\\text{{D}}}}$ a $E_{{\\text{{def}},2,\\text{{H}}}}$ – doporučeno pro cílenou kontrolu SZZ (místo zbytečného přehutňování).\n"
                        f"* 🟥 **Červená (Riziko):** Horní mez predikce buňky $E_{{\\text{{def}},2,\\text{{H}}}} < {target_min_e:.1f}$ MPa – vyžaduje dohutnění nebo geotechnické vysvětlení (např. neopřený okraj bez boční opory)."
                    )
        else:
            st.error("Žádná data neprošla filtrem (Nenalezeny vibrační pojezdy vpřed s platnou hodnotou Kb).")
    else:
        st.error("Žádná data neprošla filtrem (Nenalezeny vibrační pojezdy nebo byla všechna data vyřazena provozním filtrem).")
