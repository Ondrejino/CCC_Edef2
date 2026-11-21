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
st.title("CCC Prediktor Edef2")
st.caption("Prediktivní transformace relativních hodnot válce (poslední vibrační pojezd vpřed) na modul přetvoření Edef2 včetně statistického intervalu predikce.")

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
    col_edef = next((c for c in df_zk.columns if any(k in str(c).lower() for k in ['edef', 'e_def', 'modul'])), None)

    if not (col_lat_zk and col_lon_zk and col_edef):
        return None, "Nenalezeny povinné sloupce (Lat, Lon, Edef2)."

    df_zk = df_zk.rename(columns={col_nazev: 'ID', col_lat_zk: 'Lat', col_lon_zk: 'Lon', col_edef: 'Edef2'})
    df_zk['Lat'] = pd.to_numeric(df_zk['Lat'].astype(str).str.replace(',', '.'), errors='coerce')
    df_zk['Lon'] = pd.to_numeric(df_zk['Lon'].astype(str).str.replace(',', '.'), errors='coerce')
    df_zk['Edef2'] = pd.to_numeric(df_zk['Edef2'].astype(str).str.replace(',', '.'), errors='coerce')
    df_zk['Aktivní'] = True
    df_zk = df_zk.dropna(subset=['Lat', 'Lon', 'Edef2'])
    return df_zk, None

# --- 3. STATISTICKÉ JÁDRO (INTERVAL PREDIKCE) ---
def spocitej_model_z_dat(x, y):
    n = len(x)
    if n < 3:
        return None, "Pro výpočet statistického intervalu predikce jsou potřeba alespoň 3 aktivní zkoušky."
    sxx = float(np.sum((x - np.mean(x)) ** 2))
    if sxx <= 1e-12:
        return None, "Všechny aktivní zkoušky mají totožnou hodnotu Kb – regresi nelze určit."

    slope, intercept, r_value, p_value, _ = linregress(x, y)
    y_pred = slope * x + intercept
    residuals = y - y_pred
    sse = float(np.sum(residuals ** 2))
    se = float(np.sqrt(sse / (n - 2)))        # Nevychýlená směrodatná chyba regrese (df = n - 2)
    rmse = float(np.sqrt(sse / n))            # RMSE pro porovnání

    model = {
        "a": float(slope),
        "b": float(intercept),
        "r2": float(r_value ** 2),
        "p_value": float(p_value),
        "n": int(n),
        "se": se,
        "rmse": rmse,
        "x_mean": float(np.mean(x)),
        "sxx": sxx,
        "kb_min": float(np.min(x)),
        "kb_max": float(np.max(x)),
    }
    return model, None

def predikuj_s_intervalem(kb_vals, model, conf_level):
    """
    Vrací predikci Edef2 a jednostrannou dolní/horní mez predikce pro nové jednotlivé pozorování
    na hladině spolehlivosti conf_level (např. 0.90 = 90 % jednostranná spolehlivost).
    """
    kb = np.asarray(kb_vals, dtype=float)
    df_deg = model["n"] - 2
    t_crit = float(student_t.ppf(conf_level, df_deg))

    y_pred = model["a"] * kb + model["b"]
    se_pred = model["se"] * np.sqrt(1.0 + (1.0 / model["n"]) + ((kb - model["x_mean"]) ** 2) / model["sxx"])
    margin = t_crit * se_pred

    y_lower = y_pred - margin
    y_upper = y_pred + margin
    return y_pred, y_lower, y_upper, margin, t_crit

def najdi_cilove_kb(target_e, model, conf_level):
    """Vypočte nominální Kb (střed regrese) a bezpečné cílové Kb (dolní mez predikce = target_e)."""
    if model["a"] <= 0:
        return None, None

    kb_nom = (target_e - model["b"]) / model["a"]
    # Numerické vyhledání bezpečné hranice (zelená zóna: y_lower(kb) >= target_e)
    kb_grid = np.linspace(max(0.0, kb_nom), kb_nom + max(50.0, 5.0 * (model["kb_max"] - model["kb_min"] + 10.0)), 4000)
    _, y_low, _, _, _ = predikuj_s_intervalem(kb_grid, model, conf_level)
    idx_ok = np.where(y_low >= target_e)[0]
    kb_safe = float(kb_grid[idx_ok[0]]) if len(idx_ok) > 0 else None
    return float(kb_nom), kb_safe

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

@st.cache_data(show_spinner="Počítám geodetickou kinematiku...")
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

    df_valid = df[df['speed_kmh'] >= min_speed_kmh].copy()
    df_fwd_vib = df_valid[(df_valid['is_vibrating'] == True) & (df_valid['is_reverse'] == False)].copy()

    if not df_fwd_vib.empty:
        _, _, dist_valid = geod.inv(df_fwd_vib['drum_lon'].shift().bfill().values, df_fwd_vib['drum_lat'].shift().bfill().values, df_fwd_vib['drum_lon'].values, df_fwd_vib['drum_lat'].values)
        df_fwd_vib['step_dist'] = np.clip(dist_valid, 0.1, 10.0)

        c1x, c1y, c2x, c2y, c3x, c3y, c4x, c4y = vytvor_geometrii_pasu(df_fwd_vib, roller_width)
        df_fwd_vib['c1x'], df_fwd_vib['c1y'] = c1x, c1y
        df_fwd_vib['c2x'], df_fwd_vib['c2y'] = c2x, c2y
        df_fwd_vib['c3x'], df_fwd_vib['c3y'] = c3x, c3y
        df_fwd_vib['c4x'], df_fwd_vib['c4y'] = c4x, c4y

    return df_fwd_vib

# --- 5. EXAKTNÍ RASTERIZACE PŘES MATPLOTLIB PATH ---
@st.cache_data(show_spinner="Rasterizuji polygony (Poslední vibrační pojezdy vpřed)...")
def rasterizuj_do_mrizky(df, grid_size, avg_lat, col_stiff):
    if df.empty:
        return pd.DataFrame()

    df_work = df[['c1x', 'c1y', 'c2x', 'c2y', 'c3x', 'c3y', 'c4x', 'c4y', col_stiff, 'parsed_time']].copy()
    df_work.columns = ['c1x', 'c1y', 'c2x', 'c2y', 'c3x', 'c3y', 'c4x', 'c4y', 'kb', 'time']

    lat_f = METERS_PER_DEGREE
    lon_f = METERS_PER_DEGREE * np.cos(np.radians(avg_lat))

    c1x_m, c1y_m = df_work['c1x'].values * lon_f, df_work['c1y'].values * lat_f
    c2x_m, c2y_m = df_work['c2x'].values * lon_f, df_work['c2y'].values * lat_f
    c3x_m, c3y_m = df_work['c3x'].values * lon_f, df_work['c3y'].values * lat_f
    c4x_m, c4y_m = df_work['c4x'].values * lon_f, df_work['c4y'].values * lat_f

    kbs = df_work['kb'].values
    times = df_work['time'].values

    raster_records = []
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
        for pt in pts[mask]:
            raster_records.append({
                'grid_x_m': pt[0] - grid_size / 2,
                'grid_y_m': pt[1] - grid_size / 2,
                'kb': kbs[i],
                'time': times[i]
            })

    df_raster = pd.DataFrame(raster_records)
    if not df_raster.empty:
        idx_last = df_raster.groupby(['grid_x_m', 'grid_y_m'])['time'].idxmax()
        df_final = df_raster.loc[idx_last].copy().reset_index(drop=True)
        df_final['cell_lon'] = (df_final['grid_x_m'] + grid_size / 2) / lon_f
        df_final['cell_lat'] = (df_final['grid_y_m'] + grid_size / 2) / lat_f
        return df_final
    return pd.DataFrame()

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

        st.header("📍 4. Kalibrace a Požadavky")
        cal_mode = st.radio(
            "Režim modelu",
            ["Nová kalibrace (CSV zkoušek)", "Načíst hotovou kalibraci (JSON)"]
        )

        target_min_e = st.number_input("Cílový požadavek Edef2 (MPa)", value=45.0, step=5.0)
        conf_pct = st.slider("Spolehlivost predikce – jednostranná (%)", 80, 95, 90, 1, help="Určuje šířku modrého pásma nejistoty přes Studentovo t-rozdělení. 90 % znamená 90% jistotu, že zelená plocha je nad požadavkem.")
        conf_level = conf_pct / 100.0
        polomer_okoli = st.number_input("Poloměr pro průměr Kb (m)", value=0.5, step=0.1)

        if cal_mode == "Nová kalibrace (CSV zkoušek)":
            uploaded_zkousky = st.file_uploader("Nahrát CSV se zkouškami Edef2", type=['csv'])
            if uploaded_zkousky is not None:
                try:
                    df_zk, err = nacti_zkousky_csv(uploaded_zkousky)
                    if err:
                        st.error(err)
                    else:
                        df_zkousky = df_zk
                        st.success(f"Načteno {len(df_zkousky)} zkoušek Edef2.")
                except Exception as e:
                    st.error(f"Chyba: {e}")
        else:
            uploaded_model = st.file_uploader("Nahrát kalibrační soubor (.json)", type=['json'])
            if uploaded_model is not None:
                try:
                    loaded_model = json.loads(uploaded_model.getvalue().decode("utf-8"))
                    req_keys = {"a", "b", "r2", "p_value", "n", "se", "x_mean", "sxx", "kb_min", "kb_max"}
                    if not req_keys.issubset(loaded_model.keys()):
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
    df_fwd_vib = zpracuj_geodata(df_raw, col_lat, col_lon, col_stiff, col_vib, col_time, col_speed, col_dir, offset_fwd, offset_right, min_speed_kmh, roller_width)

    if not df_fwd_vib.empty:
        avg_lat = df_fwd_vib['drum_lat'].mean()
        df_final_raw = rasterizuj_do_mrizky(df_fwd_vib, grid_size, avg_lat, col_stiff)
        df_final = df_final_raw.dropna(subset=['kb']).copy()

        if not df_final.empty:
            cos_corr = 1 / np.cos(np.radians(avg_lat))
            map_layout = dict(scaleanchor="x", scaleratio=cos_corr, tickformat=".7f", hoverformat=".7f")
            bins = 15

            tab1, tab2, tab3, tab4 = st.tabs(["🗺️ 1. Mapa Válce (Kb)", "📈 2. Korelace & Model", "🚧 3. Heatmapa (Edef2)", "🚦 4. Vyhodnocení"])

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
                            val_kb = df_final.loc[vzdal[in_radius].index, 'kb'].mean()
                            korelace_data.append({'ID': row['ID'], 'Lat': row['Lat'], 'Lon': row['Lon'], 'Edef2': row['Edef2'], 'Kb': val_kb, 'Aktivní': row['Aktivní']})
                    else:
                        idx_min = vzdal.idxmin()
                        if vzdal[idx_min] < 5.0:
                            val_kb = df_final.loc[idx_min, 'kb']
                            korelace_data.append({'ID': row['ID'], 'Lat': row['Lat'], 'Lon': row['Lon'], 'Edef2': row['Edef2'], 'Kb': val_kb, 'Aktivní': row['Aktivní']})

            df_kor = pd.DataFrame(korelace_data)

            # --- TAB 1: SUROVÁ MAPA KB ---
            with tab1:
                st.subheader("Finální povrchová tuhost (Poslední vibrační pojezdy vpřed)")
                fig1 = go.Figure()

                zmin, zmax = np.nanpercentile(df_final['kb'], 5), np.nanpercentile(df_final['kb'], 95)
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
                        hovertext=df_kor['Edef2'].astype(str) + " MPa", name="Zkoušky"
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
                        st.subheader("Kalibrační model: Válec vs. Zkoušky")
                        st.markdown("**Správa zkoušek (vypněte anomálie):**")
                        edited_kor = st.data_editor(df_kor, hide_index=True, use_container_width=True)
                        active_data = edited_kor[edited_kor['Aktivní'] == True].dropna(subset=['Kb', 'Edef2'])

                        model, err_msg = spocitej_model_z_dat(active_data['Kb'].values, active_data['Edef2'].values)
                        if err_msg:
                            st.warning(err_msg)
                        else:
                            active_model = model

                            # Hodnocení kvality dle třístupňové metodiky
                            if active_model["a"] <= 0:
                                st.error(f"Záporný nebo nulový sklon regrese (a = {active_model['a']:.3f}) – nelze použít pro hodnocení únosnosti!")
                            elif active_model["r2"] >= 0.70 and active_model["p_value"] < 0.05:
                                st.success(f"**Stupeň 2 – Vysoká spolehlivost (R² ≥ 0,70):** Vhodné pro cílovou hodnotu Kb, cílenou kontrolu a vyšší redukci bodových zkoušek.")
                            elif active_model["r2"] >= 0.50 and active_model["p_value"] < 0.05:
                                st.info(f"**Stupeň 1 – Základní kalibrace (0,50 ≤ R² < 0,70):** Vhodné pro plošnou kontrolu homogenity a základní redukci zkoušek.")
                            else:
                                st.warning(f"**Kalibrace nevyhovuje (R² < 0,50 nebo p ≥ 0,05):** Doporučeno použít CCC pouze pro evidenci počtu pojezdů.")

                            st.markdown(
                                f"**Rovnice:** `Edef2 = {active_model['a']:.3f} * Kb + {active_model['b']:.2f}` &nbsp;|&nbsp; "
                                f"**R²:** `{active_model['r2']:.3f}` &nbsp;|&nbsp; "
                                f"**p-hodnota:** `{active_model['p_value']:.4f}` &nbsp;|&nbsp; "
                                f"**Chyba regrese (s_e, df={active_model['n']-2}):** `±{active_model['se']:.2f} MPa` "
                                f"*(RMSE: ±{active_model['rmse']:.2f} MPa)*"
                            )

                            # Graf s křivkou intervalu predikce
                            x_vals = active_data['Kb'].values
                            x_curve = np.linspace(max(0.0, x_vals.min() * 0.85), x_vals.max() * 1.15, 120)
                            y_c, y_low_c, y_up_c, _, t_crit = predikuj_s_intervalem(x_curve, active_model, conf_level)

                            fig2 = go.Figure()
                            # Vyplněný interval predikce
                            fig2.add_trace(go.Scatter(
                                x=np.concatenate([x_curve, x_curve[::-1]]),
                                y=np.concatenate([y_up_c, y_low_c[::-1]]),
                                fill='toself', fillcolor='rgba(59, 130, 246, 0.18)',
                                line=dict(color='rgba(59, 130, 246, 0.4)', dash='dot'),
                                name=f'Pásmo predikce (jednostr. {conf_pct} %, t={t_crit:.2f})'
                            ))
                            fig2.add_trace(go.Scatter(x=x_curve, y=y_c, mode='lines', name='Regresní přímka', line=dict(color='green', width=2)))
                            fig2.add_trace(go.Scatter(
                                x=active_data['Kb'], y=active_data['Edef2'], mode='markers+text',
                                name='Aktivní zkoušky', text=active_data['ID'], textposition="top center",
                                marker=dict(size=11, color='blue')
                            ))

                            inactive_data = edited_kor[edited_kor['Aktivní'] == False]
                            if not inactive_data.empty:
                                fig2.add_trace(go.Scatter(
                                    x=inactive_data['Kb'], y=inactive_data['Edef2'], mode='markers',
                                    name='Vyřazené', text=inactive_data['ID'],
                                    marker=dict(size=10, color='red', symbol='x')
                                ))

                            fig2.add_hline(y=target_min_e, line_dash="dash", line_color="red", annotation_text=f"Požadavek {target_min_e:.0f} MPa")
                            fig2.update_layout(xaxis_title="Hodnota Válce Kb_x [MN/m]", yaxis_title="Naměřené Edef2 [MPa]", height=520)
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
                                    "stroj_parametry": {
                                        "offset_fwd": offset_fwd,
                                        "offset_right": offset_right,
                                        "roller_width": roller_width,
                                        "grid_size": grid_size,
                                        "polomer_okoli": polomer_okoli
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
                        st.subheader(f"Načtený kalibrační model: {active_model.get('nazev', 'Bez názvu')}")
                        if active_model.get("poznamka"):
                            st.caption(f"Poznámka: {active_model['poznamka']} | Vytvořeno: {active_model.get('vytvoreno', '—')}")

                        # Kontrola shody nastavení stroje oproti kalibraci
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

                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Rovnice", f"{active_model['a']:.2f}·Kb + {active_model['b']:.1f}")
                        c2.metric("R² (p-hodnota)", f"{active_model['r2']:.3f} (p={active_model['p_value']:.4f})")
                        c3.metric("Chyba regrese s_e", f"±{active_model['se']:.2f} MPa (n={active_model['n']})")
                        c4.metric("Kalibrovaný rozsah Kb", f"{active_model['kb_min']:.1f} – {active_model['kb_max']:.1f}")

                        # Vizualizace křivky modelu + případných ověřovacích zkoušek
                        x_lo = min(active_model["kb_min"], float(df_final['kb'].quantile(0.05))) * 0.9
                        x_hi = max(active_model["kb_max"], float(df_final['kb'].quantile(0.95))) * 1.1
                        x_curve = np.linspace(max(0.0, x_lo), x_hi, 120)
                        y_c, y_low_c, y_up_c, _, t_crit = predikuj_s_intervalem(x_curve, active_model, conf_level)

                        fig2 = go.Figure()
                        fig2.add_trace(go.Scatter(
                            x=np.concatenate([x_curve, x_curve[::-1]]),
                            y=np.concatenate([y_up_c, y_low_c[::-1]]),
                            fill='toself', fillcolor='rgba(59, 130, 246, 0.18)',
                            line=dict(color='rgba(59, 130, 246, 0.4)', dash='dot'),
                            name=f'Pásmo predikce (jednostr. {conf_pct} %, t={t_crit:.2f})'
                        ))
                        fig2.add_trace(go.Scatter(x=x_curve, y=y_c, mode='lines', name='Kalibrační přímka', line=dict(color='green', width=2)))
                        if not df_kor.empty:
                            fig2.add_trace(go.Scatter(
                                x=df_kor['Kb'], y=df_kor['Edef2'], mode='markers+text',
                                name='Ověřovací zkoušky TDS', text=df_kor['ID'], textposition="top center",
                                marker=dict(size=11, color='orange', symbol='diamond')
                            ))
                        fig2.add_hline(y=target_min_e, line_dash="dash", line_color="red", annotation_text=f"Požadavek {target_min_e:.0f} MPa")
                        fig2.update_layout(xaxis_title="Hodnota Válce Kb_x [MN/m]", yaxis_title="Predikované Edef2 [MPa]", height=480)
                        st.plotly_chart(fig2, use_container_width=True)

            # Centrální výpočet predikce pro Tab 3 a Tab 4
            model_valid = active_model is not None and active_model["a"] > 0
            if model_valid:
                y_pred, y_low, y_up, y_margin, t_crit_val = predikuj_s_intervalem(df_final['kb'].values, active_model, conf_level)
                df_final['Edef2_pred'] = y_pred
                df_final['Edef2_low'] = y_low
                df_final['Edef2_up'] = y_up
                df_final['Edef2_margin'] = y_margin

            # --- TAB 3: HEATMAPA EDEF2 ---
            with tab3:
                if not model_valid:
                    st.info("Vytvořte nebo načtěte platný kalibrační model (s kladným sklonem) v Tabu 2.")
                else:
                    st.subheader("Predikovaná Inženýrská Mapa (Heatmapa Edef2)")
                    fig3 = go.Figure()
                    emin = max(0.0, float(np.nanpercentile(df_final['Edef2_pred'], 5)))
                    emax = max(emin + 10.0, float(np.nanpercentile(df_final['Edef2_pred'], 95)))

                    df_final['color_bin_edef'] = np.clip(np.floor((df_final['Edef2_pred'] - emin) / (emax - emin + 1e-9) * bins), 0, bins - 1)
                    for b in range(bins):
                        df_bin = df_final[df_final['color_bin_edef'] == b]
                        val_center = emin + (b + 0.5) * ((emax - emin) / bins)
                        trace = generuj_mrizku_trace(df_bin, grid_size, avg_lat, val_center, 'Viridis', emin, emax, f"Edef2 ~{val_center:.0f}")
                        if trace:
                            fig3.add_trace(trace)

                    fig3.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(colorscale='Viridis', cmin=emin, cmax=emax, showscale=True, colorbar=dict(title="Edef2 [MPa]")), showlegend=False, hoverinfo='none'))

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
                    st.caption(f"Škála nastavena na 5.–95. percentil predikovaného Edef2 ({emin:.1f} – {emax:.1f} MPa). Chyba regrese s_e = ±{active_model['se']:.2f} MPa.")

            # --- TAB 4: SEMAFOR (JEDNOSTRANNÝ INTERVAL PREDIKCE) ---
            with tab4:
                if not model_valid:
                    st.info("Vytvořte nebo načtěte platný kalibrační model (s kladným sklonem) v Tabu 2.")
                else:
                    st.subheader(f"Semafor kvality: Jednostranný interval predikce ({conf_pct} % spolehlivost)")

                    # Klasifikace na základě lokálního intervalu predikce každé buňky
                    df_green = df_final[df_final['Edef2_low'] > target_min_e]
                    df_red = df_final[df_final['Edef2_up'] < target_min_e]
                    df_blue = df_final[(df_final['Edef2_low'] <= target_min_e) & (df_final['Edef2_up'] >= target_min_e)]

                    # Souhrn ploch a cílové Kb
                    cell_area = grid_size ** 2
                    total_cells = len(df_final)
                    total_area = total_cells * cell_area
                    pct_g = 100.0 * len(df_green) / total_cells
                    pct_b = 100.0 * len(df_blue) / total_cells
                    pct_r = 100.0 * len(df_red) / total_cells

                    kb_nom, kb_safe = najdi_cilove_kb(target_min_e, active_model, conf_level)

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Hodnocená plocha", f"{total_area:.1f} m²")
                    m2.metric("🟩 Vyhovuje", f"{pct_g:.1f} %", f"{len(df_green)*cell_area:.1f} m²", delta_color="off")
                    m3.metric("🟦 Pásmo nejistoty (TDS)", f"{pct_b:.1f} %", f"{len(df_blue)*cell_area:.1f} m²", delta_color="off")
                    m4.metric("🟥 Riziko nedohutnění", f"{pct_r:.1f} %", f"{len(df_red)*cell_area:.1f} m²", delta_color="off")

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
                    trace_blue = generuj_mrizku_trace(df_blue, grid_size, avg_lat, 'rgba(59, 130, 246, 0.9)', 'Turbo', 0, 1, f"Nejistota – cílená kontrola ({pct_b:.1f} %)")
                    trace_red = generuj_mrizku_trace(df_red, grid_size, avg_lat, 'rgba(239, 68, 68, 0.9)', 'Turbo', 0, 1, f"Riziko – pod limitem ({pct_r:.1f} %)")

                    for tr in (trace_green, trace_blue, trace_red):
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

                    fig4.update_layout(yaxis=map_layout, height=700, margin=dict(l=0, r=0, t=0, b=0), showlegend=True, legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01))
                    fig4.update_xaxes(autorange="reversed")
                    st.plotly_chart(fig4, use_container_width=True)

                    kb_info = f"Nominální Kb pro {target_min_e:.0f} MPa = **{kb_nom:.1f} MN/m**"
                    if kb_safe is not None:
                        kb_info += f" &nbsp;|&nbsp; Bezpečná cílová hodnota do kabiny (**zelená zóna, {conf_pct} %**) = **≥ {kb_safe:.1f} MN/m**"

                    st.markdown(
                        f"**Parametry vyhodnocení (Cíl = {target_min_e:.1f} MPa | s_e = ±{active_model['se']:.1f} MPa | t({conf_pct} %, df={active_model['n']-2}) = {t_crit_val:.2f}):**\n"
                        f"* {kb_info}\n"
                        f"* 🟩 **Zelená (Vyhovuje):** Dolní mez predikce buňky **> {target_min_e:.1f} MPa** ({conf_pct}% statistická spolehlivost splnění limitu).\n"
                        f"* 🟦 **Modrá (Pásmo nejistoty):** Požadavek {target_min_e:.1f} MPa leží uvnitř intervalu predikce – doporučeno pro cílenou kontrolu TDS.\n"
                        f"* 🟥 **Červená (Riziko):** Horní mez predikce buňky **< {target_min_e:.1f} MPa** ({conf_pct}% statistická spolehlivost nesplnění limitu)."
                    )
    else:
        st.error("Žádná data neprošla filtrem (Nenalezeny vibrační pojezdy vpřed).")
