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

# GLOBÁLNÍ KONSTANTY
METERS_PER_DEGREE = 111320.0  

# --- 1. NASTAVENÍ APLIKACE ---
st.set_page_config(page_title="CCC Prediktor Edef2", layout="wide")
st.title("CCC Prediktor Edef2")
st.caption("Prediktivní transformace relativních hodnot válce na absolutní modul přetvoření (Edef2) pomocí geodetické rasterizace.")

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
            if slovo in str(col).lower(): return col
    return columns[0] if len(columns) > 0 else None

# --- 3. GEODETICKÉ JÁDRO & POLYGONY ---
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
    if len(df) < 5: return pd.DataFrame()

    geod = Geod(ellps="WGS84")
    df['smooth_lon'] = df[col_lon].rolling(5, min_periods=1, center=True).mean()
    df['smooth_lat'] = df[col_lat].rolling(5, min_periods=1, center=True).mean()
    
    step = 2
    fwd_az, _, _ = geod.inv(df['smooth_lon'].shift(step).bfill().values, df['smooth_lat'].shift(step).bfill().values, df['smooth_lon'].values, df['smooth_lat'].values)
    df['heading'] = fwd_az % 360
    
    # Detekce směru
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
    
    # --- FILTRACE: Pouze vibrační pojezdy VPŘED ---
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

# --- 4. EXAKTNÍ RASTERIZACE PŘES MATPLOTLIB PATH ---
@st.cache_data(show_spinner="Rasterizuji polygony (Poslední vibrační pojezdy vpřed)...")
def rasterizuj_do_mrizky(df, grid_size, avg_lat, col_stiff):
    if df.empty: return pd.DataFrame()
    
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
        xx, yy = np.meshgrid(g_xs + grid_size/2, g_ys + grid_size/2)
        pts = np.column_stack((xx.flatten(), yy.flatten()))
        
        mask = poly_path.contains_points(pts)
        for pt in pts[mask]:
            raster_records.append({
                'grid_x_m': pt[0] - grid_size/2,
                'grid_y_m': pt[1] - grid_size/2,
                'kb': kbs[i],
                'time': times[i]
            })
            
    df_raster = pd.DataFrame(raster_records)
    
    if not df_raster.empty:
        # PONECHÁNÍ POUZE POSLEDNÍHO ČASOVÉHO ZÁZNAMU V BUŇCE
        idx_last = df_raster.groupby(['grid_x_m', 'grid_y_m'])['time'].idxmax()
        df_final = df_raster.loc[idx_last].copy().reset_index(drop=True)
        
        df_final['cell_lon'] = (df_final['grid_x_m'] + grid_size/2) / lon_f
        df_final['cell_lat'] = (df_final['grid_y_m'] + grid_size/2) / lat_f
        return df_final
    return pd.DataFrame()

# --- PŮVODNÍ SUPER-RYCHLÁ METODA VYKRESLENÍ (Bins) ---
def generuj_mrizku_trace(df_grid, cell_size_m, avg_lat, color_val, color_scale, zmin, zmax, name):
    if df_grid.empty: return None
    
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
    x_flat = x_vals.flatten()
    
    y_vals = np.empty((len(c1y), 6))
    y_vals[:, 0], y_vals[:, 1], y_vals[:, 2], y_vals[:, 3], y_vals[:, 4] = c1y, c2y, c3y, c4y, c1y
    y_vals[:, 5] = np.nan
    y_flat = y_vals.flatten()
    
    # Pokud zadáme přímo barevný string (např. 'rgba(34, 197, 94, 0.9)'), použije se absolutně
    if isinstance(color_val, str): fill_color = color_val
    else: 
        norm_val = np.clip((color_val - zmin) / (zmax - zmin) if zmax > zmin else 0, 0, 1)
        fill_color = sample_colorscale(color_scale, [float(norm_val)])[0]

    return go.Scatter(x=x_flat, y=y_flat, fill='toself', mode='lines', line=dict(width=0), fillcolor=fill_color, opacity=0.9, name=name, hoverinfo='skip', showlegend=False)

# --- 6. BOČNÍ PANEL (UI) ---
with st.sidebar:
    st.header("📂 1. Data stroje")
    uploaded_file = st.file_uploader("Nahrát CSV z válce", type=['csv'])
    
    if uploaded_file:
        df_raw = nacti_surova_data(uploaded_file.getvalue())
        
        st.header("⚙️ 2. Senzory")
        col_time = st.selectbox("Čas", df_raw.columns, index=df_raw.columns.get_loc(najdi_vychozi_sloupec(df_raw.columns, ['time', 'cas'])))
        col_lat = st.selectbox("Latitude", df_raw.columns, index=df_raw.columns.get_loc(najdi_vychozi_sloupec(df_raw.columns, ['lat'])))
        col_lon = st.selectbox("Longitude", df_raw.columns, index=df_raw.columns.get_loc(najdi_vychozi_sloupec(df_raw.columns, ['lon'])))
        col_stiff = st.selectbox("Tuhost (Kb)", df_raw.columns, index=df_raw.columns.get_loc(najdi_vychozi_sloupec(df_raw.columns, ['stiff', 'kb', 'cmv'])))
        col_dir = st.selectbox("Směr (Driving State)", [None] + list(df_raw.columns), index=list(df_raw.columns).index(najdi_vychozi_sloupec(df_raw.columns, ['dir', 'smer', 'state'])) + 1 if najdi_vychozi_sloupec(df_raw.columns, ['dir', 'smer', 'state']) else 0)
        col_vib = st.selectbox("Vibrace", df_raw.columns, index=df_raw.columns.get_loc(najdi_vychozi_sloupec(df_raw.columns, ['amp', 'freq', 'vib'])))
        col_speed = st.selectbox("Rychlost", ["Vypočítat z GPS"] + list(df_raw.columns), index=0)

        st.header("📐 3. Stroj a Rastrování")
        offset_fwd = st.number_input("Posun antény podélně (m)", value=2.80, step=0.05)
        offset_right = st.number_input("Posun antény příčně (m)", value=0.26, step=0.01)
        roller_width = st.number_input("Šířka běhounu (m)", value=2.13, step=0.01)
        grid_size = st.slider("Přesnost Mřížky (m)", 0.2, 1.0, 0.5, 0.1)
        min_speed_kmh = st.number_input("Filtr stání (km/h)", value=0.5, step=0.1)

        st.header("📍 4. Data pro Kalibraci (Zkoušky)")
        # Přesunuto sem pro globální dosah ve všech záložkách
        target_min_e = st.number_input("Cílový požadavek Edef2 (MPa)", value=45.0, step=1.0)
        polomer_okoli = st.number_input("Poloměr pro průměr Kb (m)", value=1.0, step=0.1)
        uploaded_zkousky = st.file_uploader("Nahrát CSV se zkouškami Edef2", type=['csv'])
        
        df_zkousky = pd.DataFrame()
        if uploaded_zkousky is not None:
            try:
                df_zk = pd.read_csv(uploaded_zkousky, sep=r'[;,\t]', engine='python', on_bad_lines='skip')
                df_zk.columns = df_zk.columns.astype(str).str.strip().str.replace('"', '').str.replace("'", "")
                
                col_nazev = next((c for c in df_zk.columns if any(k in str(c).lower() for k in ['nazev', 'id', 'bod'])), df_zk.columns[0])
                col_lat_zk = next((c for c in df_zk.columns if any(k in str(c).lower() for k in ['lat', 'y'])), None)
                col_lon_zk = next((c for c in df_zk.columns if any(k in str(c).lower() for k in ['lon', 'x'])), None)
                col_edef = next((c for c in df_zk.columns if any(k in str(c).lower() for k in ['edef', 'e_def', 'modul'])), None)
                
                if col_lat_zk and col_lon_zk and col_edef:
                    df_zk = df_zk.rename(columns={col_nazev: 'ID', col_lat_zk: 'Lat', col_lon_zk: 'Lon', col_edef: 'Edef2'})
                    df_zk['Lat'] = pd.to_numeric(df_zk['Lat'].astype(str).str.replace(',', '.'), errors='coerce')
                    df_zk['Lon'] = pd.to_numeric(df_zk['Lon'].astype(str).str.replace(',', '.'), errors='coerce')
                    df_zk['Edef2'] = pd.to_numeric(df_zk['Edef2'].astype(str).str.replace(',', '.'), errors='coerce')
                    df_zk['Aktivní'] = True 
                    df_zkousky = df_zk.dropna(subset=['Lat', 'Lon', 'Edef2'])
                    st.success(f"Načteno {len(df_zkousky)} zkoušek Edef2.")
                else:
                    st.error(f"Nenalezeny sloupce (Lat, Lon, Edef2).")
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

            # Přidána čtvrtá záložka
            tab1, tab2, tab3, tab4 = st.tabs(["🗺️ 1. Mapa Válce (Kb)", "📈 2. Korelace & Model", "🚧 3. Heatmapa (Edef2)", "🚦 4. Vyhodnocení"])
            
            korelace_data = []
            if not df_zkousky.empty:
                lat_f, lon_f = METERS_PER_DEGREE, METERS_PER_DEGREE * np.cos(np.radians(avg_lat))
                for _, row in df_zkousky.iterrows():
                    dy = (df_final['cell_lat'] - row['Lat']) * lat_f
                    dx = (df_final['cell_lon'] - row['Lon']) * lon_f
                    vzdal = np.sqrt(dx**2 + dy**2)
                    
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
                bins = 15
                df_final['color_bin_kb'] = np.clip(np.floor((df_final['kb'] - zmin) / (zmax - zmin + 1e-9) * bins), 0, bins - 1)
                
                for b in range(bins):
                    df_bin = df_final[df_final['color_bin_kb'] == b]
                    val_center = zmin + (b + 0.5) * ((zmax - zmin) / bins)
                    trace = generuj_mrizku_trace(df_bin, grid_size, avg_lat, val_center, 'Turbo', zmin, zmax, f"Kb ~{val_center:.0f}")
                    if trace: fig1.add_trace(trace)
                
                fig1.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(colorscale='Turbo', cmin=zmin, cmax=zmax, showscale=True, colorbar=dict(title="Kb [-]")), showlegend=False, hoverinfo='none'))
                
                if not df_kor.empty:
                    fig1.add_trace(go.Scattergl(
                        x=df_kor['Lon'], y=df_kor['Lat'], mode='markers+text',
                        marker=dict(symbol='cross', size=12, color='white', line=dict(color='black', width=1)),
                        text=df_kor['ID'], textposition="top right", textfont=dict(color="black", size=12, weight="bold"),
                        hovertext=df_kor['Edef2'].astype(str) + " MPa", name="Zkoušky"
                    ))
                    
                fig1.update_layout(yaxis=map_layout, height=700, margin=dict(l=0,r=0,t=0,b=0))
                fig1.update_xaxes(autorange="reversed")
                st.plotly_chart(fig1, use_container_width=True)

            # --- TAB 2: REGRESE A KORELACE ---
            model_valid = False
            a, b_val, r2, rmse = 0, 0, 0, 0
            
            with tab2:
                if df_kor.empty:
                    st.info("Nahrajte data o zkouškách v bočním panelu pro zobrazení modelu.")
                else:
                    st.subheader("Kalibrační model: Válec vs. Zkoušky")
                    st.markdown("**Správa zkoušek (vypněte anomálie):**")
                    edited_kor = st.data_editor(df_kor, hide_index=True, use_container_width=True)
                    active_data = edited_kor[edited_kor['Aktivní'] == True].dropna(subset=['Kb', 'Edef2'])
                    
                    if len(active_data) >= 2:
                        x = active_data['Kb'].values
                        y = active_data['Edef2'].values
                        
                        slope, intercept, r_value, p_value, std_err = linregress(x, y)
                        a, b_val = slope, intercept
                        r2 = r_value**2
                        y_pred = a * x + b_val
                        rmse = np.sqrt(np.mean((y - y_pred)**2))
                        model_valid = True
                        
                        st.success(f"**Rovnice:** Edef2 = {a:.3f} * Kb + {b_val:.2f} &nbsp;&nbsp;|&nbsp;&nbsp; **R²:** {r2:.3f} &nbsp;&nbsp;|&nbsp;&nbsp; **Prům. odchylka (RMSE):** ±{rmse:.2f} MPa")
                        
                        fig2 = go.Figure()
                        fig2.add_trace(go.Scatter(x=active_data['Kb'], y=active_data['Edef2'], mode='markers', name='Aktivní zkoušky', text=active_data['ID'], marker=dict(size=12, color='blue')))
                        
                        inactive_data = edited_kor[edited_kor['Aktivní'] == False]
                        if not inactive_data.empty:
                            fig2.add_trace(go.Scatter(x=inactive_data['Kb'], y=inactive_data['Edef2'], mode='markers', name='Vyřazené', text=inactive_data['ID'], marker=dict(size=10, color='red', symbol='x')))
                        
                        x_line = np.array([x.min() * 0.9, x.max() * 1.1])
                        fig2.add_trace(go.Scatter(x=x_line, y=a * x_line + b_val, mode='lines', name='Trend', line=dict(color='green', dash='dash')))
                        
                        fig2.update_layout(xaxis_title="Hodnota Válce (Kb)", yaxis_title="Naměřené Edef2 (MPa)", height=500)
                        st.plotly_chart(fig2, use_container_width=True)
                    else:
                        st.warning("Pro výpočet modelu jsou potřeba alespoň 2 platné a aktivní zkoušky.")

            # --- TAB 3: HEATMAPA EDEF2 ---
            with tab3:
                if not model_valid:
                    st.info("Vytvořte nejprve platný kalibrační model v Tabu 2.")
                else:
                    st.subheader("Predikovaná Inženýrská Mapa (Heatmapa Edef2)")
                    
                    # Výpočet predikce
                    df_final['Edef2_pred'] = (a * df_final['kb']) + b_val
                    
                    fig3 = go.Figure()
                    emin, emax = target_min_e - (rmse*2), target_min_e + (rmse*2)
                    
                    df_final['color_bin_edef'] = np.clip(np.floor((df_final['Edef2_pred'] - emin) / (emax - emin + 1e-9) * bins), 0, bins - 1)
                    
                    for b in range(bins):
                        df_bin = df_final[df_final['color_bin_edef'] == b]
                        val_center = emin + (b + 0.5) * ((emax - emin) / bins)
                        trace = generuj_mrizku_trace(df_bin, grid_size, avg_lat, val_center, 'Viridis', emin, emax, f"Edef2 ~{val_center:.0f}")
                        if trace: fig3.add_trace(trace)
                    
                    fig3.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(colorscale='Viridis', cmin=emin, cmax=emax, showscale=True, colorbar=dict(title="Edef2 [MPa]")), showlegend=False, hoverinfo='none'))
                    
                    if not df_kor.empty:
                        fig3.add_trace(go.Scattergl(
                            x=df_kor['Lon'], y=df_kor['Lat'], mode='markers+text',
                            marker=dict(symbol='cross', size=12, color='white', line=dict(color='black', width=1)),
                            text=df_kor['ID'], textposition="top right", textfont=dict(color="black", size=12, weight="bold"),
                            hovertext=df_kor['Edef2'].astype(str) + " MPa", name="Zkoušky"
                        ))
                    
                    fig3.update_layout(yaxis=map_layout, height=700, margin=dict(l=0,r=0,t=0,b=0))
                    fig3.update_xaxes(autorange="reversed")
                    st.plotly_chart(fig3, use_container_width=True)
                    st.caption(f"Model aplikován s plošnou odchylkou ±{rmse:.2f} MPa. Hodnoty pod limit barevné škály reprezentují riziko nedohutnění.")

            # --- TAB 4: SEMAFOR (Nová klasifikace) ---
            with tab4:
                if not model_valid:
                    st.info("Vytvořte nejprve platný kalibrační model v Tabu 2.")
                else:
                    st.subheader("Semafor kvality: Zóna spolehlivosti Edef2")
                    
                    limit_down = target_min_e - rmse
                    limit_up = target_min_e + rmse
                    
                    df_red = df_final[df_final['Edef2_pred'] < limit_down]
                    df_blue = df_final[(df_final['Edef2_pred'] >= limit_down) & (df_final['Edef2_pred'] <= limit_up)]
                    df_green = df_final[df_final['Edef2_pred'] > limit_up]
                    
                    fig4 = go.Figure()
                    
                    # Generování vrstev s absolutními barvami
                    trace_green = generuj_mrizku_trace(df_green, grid_size, avg_lat, 'rgba(34, 197, 94, 0.9)', 'Turbo', 0, 1, "Vyhovuje (Nad limitem)")
                    trace_blue = generuj_mrizku_trace(df_blue, grid_size, avg_lat, 'rgba(59, 130, 246, 0.9)', 'Turbo', 0, 1, "V toleranci (Nejistota modelu)")
                    trace_red = generuj_mrizku_trace(df_red, grid_size, avg_lat, 'rgba(239, 68, 68, 0.9)', 'Turbo', 0, 1, "Riziko (Pod limitem)")
                    
                    if trace_green:
                        trace_green.showlegend = True
                        fig4.add_trace(trace_green)
                    if trace_blue:
                        trace_blue.showlegend = True
                        fig4.add_trace(trace_blue)
                    if trace_red:
                        trace_red.showlegend = True
                        fig4.add_trace(trace_red)
                    
                    if not df_kor.empty:
                        fig4.add_trace(go.Scattergl(
                            x=df_kor['Lon'], y=df_kor['Lat'], mode='markers+text',
                            marker=dict(symbol='cross', size=12, color='white', line=dict(color='black', width=1)),
                            text=df_kor['ID'], textposition="top right", textfont=dict(color="black", size=12, weight="bold"),
                            hovertext=df_kor['Edef2'].astype(str) + " MPa", name="Zkoušky", showlegend=False
                        ))
                    
                    fig4.update_layout(yaxis=map_layout, height=700, margin=dict(l=0,r=0,t=0,b=0), showlegend=True, legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01))
                    fig4.update_xaxes(autorange="reversed")
                    st.plotly_chart(fig4, use_container_width=True)
                    
                    st.markdown(f"**Vysvětlivky (Cílový požadavek = {target_min_e} MPa | Odchylka = ±{rmse:.1f} MPa):**\n"
                                f"* 🟩 **Zelená (Vyhovuje):** Hodnoty **> {limit_up:.1f} MPa** (Spolehlivě nad požadavkem i s ohledem na chybu modelu)\n"
                                f"* 🟦 **Modrá (Pásmo nejistoty):** Hodnoty **od {limit_down:.1f} do {limit_up:.1f} MPa** (Pohybuje se kolem požadavku v rámci odchylky)\n"
                                f"* 🟥 **Červená (Riziko):** Hodnoty **< {limit_down:.1f} MPa** (Spolehlivě pod limitem)")

    else:
        st.error("Žádná data neprošla filtrem (Nenalezeny vibrační pojezdy vpřed).")
