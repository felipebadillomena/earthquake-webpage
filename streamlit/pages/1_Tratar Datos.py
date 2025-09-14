# pages/plot_map.py
import streamlit as st
import mapTools as mt
import numpy as np
from  EstimateMc import maxc, gft, mbs, emr,mbass
import pandas as pd
from st_mui_table import st_mui_table
from types import SimpleNamespace
import bisect
from IngenieriaDeCaracteristicas_opt import engineer_features
EARTH_R = 6371000.0  # metros

@st.cache_data(show_spinner=False)
def df_checksum(df: pd.DataFrame) -> str:
    # Firma ligera del DF para cacheo (solo columnas relevantes)
    cols = [c for c in ["LAT","LON","MAG"] if c in df.columns]
    return pd.util.hash_pandas_object(df[cols], index=True).sum().__int__().__str__()

@st.cache_data(show_spinner=False)
def distance_haversine(df_lat, df_lon, lat0, lon0, radius_m):
    EARTH_R = 6371000.0
    lat1 = np.radians(df_lat)
    lon1 = np.radians(df_lon)
    lat2 = np.radians(lat0)
    lon2 = np.radians(lon0)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat*0.5)**2 + np.cos(lat1)*np.cos(lat2)*(np.sin(dlon*0.5)**2)
    c = 2*np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    dist = EARTH_R * c
    return dist  # devolvemos vector; el filtrado queda fuera


@st.cache_resource(show_spinner=False)   
def compute_mc_block(magnitudes: np.ndarray, mbin: float):
    mc_maxc = maxc(magnitudes, mbin)['Mc']
    mc_gft  = gft(magnitudes, mbin)['Mc']
    mc_mbs  = mbs(magnitudes, mbin)['Mc']
    mc_emr  = emr(magnitudes, mbin)['Mc']
    mc_mbass = mbass(magnitudes, mbin)[0]
    return {
        'Método': ['MAXC','GFT','MBS','EMR','MBASS'],
        'Mc': [mc_maxc, mc_gft, mc_mbs, mc_emr, mc_mbass]
    }
@st.cache_data(show_spinner=False)
def count_above_thresholds(mags_sorted: np.ndarray, thresholds: list[float]):
    # mags_sorted ascendente; usa búsqueda binaria para contar >= th
    n = len(mags_sorted)
    return [n - bisect.bisect_left(mags_sorted, th) for th in thresholds]

class AttrNamespace(SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)
    def __getitem__(self, key):
        return getattr(self, key)
    def __setitem__(self, key, value):
        setattr(self, key, value)

@st.cache_resource(show_spinner=False)  # <-- no serializa el retorno
def build_map_cached(center, real_m, df_on_radio):
    state = AttrNamespace(center=center, real_m=real_m, df_on_radio=df_on_radio)
    return mt.plot_density_map(state, 1.0)

def do_something(row):
    with st.spinner("Procesando..."):
        out = engineer_features(
            st.session_state.df_on_radio,
            mc=row['Mc'],
            mbin=0.1,
            window_events=50,
            output_csv=None,  # <- no escribir a disco
        )


    # Aún si está vacío, permitimos descargar con el esquema correcto
    if out is None or out.empty:
        st.warning("No hay datos después de filtrar por Mc. Se descargará un CSV vacío con cabeceras.")
        # cabeceras esperadas (coinciden con engineer_features)
        cols = [
            'datetime','LAT','LON','DEP','rolling_mean_depth_30_days','MAG','T_since_last','b_value',
            'b_i_2','b_i_2_4','b_i_4_6','b_i_6_8','b_i_8_10','max_mag_last_week','std_mag_30_days',
            'sum_mean_square_deviation','delta_M','T_elapsed_time','mean_time_between_events',
            'coefficient_of_variation','sqrt_E_sum','earthquakes_last_30_days','max_MAG_next_30d','mag_class'
        ]
        import pandas as pd
        out = pd.DataFrame(columns=cols)

    if df.empty:
        st.session_state.df_on_radio = None
    else:
        st.session_state.df_processed_data  = out
    # convertir a CSV en memoria
    csv_bytes = out.to_csv(index=False).encode("utf-8")
    fname = f"datos_procesados_{row['Método']}.csv"

    st.download_button(
        label="⬇️ Descargar CSV",
        data=csv_bytes,
        file_name=fname,
        mime="text/csv"
    )
    
# ==== 1) Subida de archivo ====
if st.session_state.df is not None:
    st.subheader("✅ Datos importados")
    st.caption(f"Filas: {len(st.session_state.df)}")
uploaded_file = st.file_uploader("Sube tu archivo", type=["txt", "csv", "v1.1"])
df = None
if uploaded_file is not None:
    try:
        df = mt.procesar_archivo(uploaded_file)
        st.session_state.df = df  # Guardar DataFrame en el estado de sesión
        st.subheader("✅ Datos importados")
        st.caption(f"Filas: {len(df)}")
    except Exception as e:
        st.error(f"Error al procesar el archivo: {e}")

# ==== 2) Inputs de coordenadas y radio ====
st.divider()
st.subheader("Centro y radio de búsqueda")

col1, col2 = st.columns(2)
with col1:
    center = st.session_state.get("center")

    st.number_input(
        "Latitud",
        min_value=-90.0, max_value=90.0,
        key="lat",  # se guarda en session_state
        value = float(center[0]) if center and center[0] is not None else 0.0
    )
with col2:
    st.number_input(
        "Longitud",
        min_value=-180.0, max_value=180.0,
        key="lon",
        value = float(center[1]) if center and center[1] is not None else 0.0
    )

st.session_state.real_km = st.number_input(
    "Radio (km)",
    min_value=0.1, max_value=10000.0,
    value=float(st.session_state.real_km)
)
st.session_state.real_m = st.session_state.real_km * 1000.0

# ==== 3) Botón para filtrar y ver mapa ====
st.divider()
# tras cargar df...
if "last_params" not in st.session_state:
    st.session_state.last_params = None
if "df_mc" not in st.session_state:
    st.session_state.df_mc = None
if "selected_row" not in st.session_state:
    st.session_state.selected_row = None

# ----- Botón de filtrado -----
if st.button("Filtrar por coordenadas y radio", key="btn_filtrar"):
    if st.session_state.df is None or getattr(st.session_state.df, "empty", True):
        st.warning("Primero sube un archivo con datos.")
        st.stop()
    st.session_state.center = (st.session_state.lat, st.session_state.lon)
    st.session_state.real_m = st.session_state.real_km * 1000.0
    st.session_state.filtered = True

# ----- Solo recalcular si cambian parámetros/datos -----
if st.session_state.get("filtered", False) and st.session_state.df is not None:
    df = st.session_state.df
    sig = (float(st.session_state.center[0]),
           float(st.session_state.center[1]),
           float(st.session_state.real_m),
           df_checksum(df))  # firma del DF

    if st.session_state.last_params != sig:
        # 1) Distancias (cacheadas por vector)
        dist_vec = distance_haversine(
            df["LAT"].to_numpy(),
            df["LON"].to_numpy(),
            st.session_state.center[0],
            st.session_state.center[1],
            st.session_state.real_m
        )
        mask = dist_vec <= st.session_state.real_m
        df_en_radio = df.loc[mask].copy()
        df_en_radio["distance_m"] = dist_vec[mask]
        st.session_state.df_on_radio = df_en_radio

        # 2) Mc + recuentos (todo cacheado)
        mbin = 0.1
        magnitudes = st.session_state.df_on_radio["MAG"].to_numpy()
        mc_dict = compute_mc_block(magnitudes, mbin)
        mags_sorted = np.sort(magnitudes)
        counts = count_above_thresholds(mags_sorted, mc_dict["Mc"])
        st.session_state.df_mc = pd.DataFrame({
            "Método": mc_dict["Método"],
            "Mc": mc_dict["Mc"],
            "Número de eventos": counts
        })

        st.session_state.last_params = sig  # <-- marca que ya está al día

    # ---- UI ligera (no dispara cálculos) ----
    st.title("Terremotos dentro del radio")
    st.write(f"Eventos dentro del radio: {len(st.session_state.df_on_radio)}")
    try:
        # Generar mapa solo si el usuario lo pide
     
        fig, ax = build_map_cached(
            st.session_state.center,
            st.session_state.real_m,
            st.session_state.df_on_radio
        )
        with st.expander("Mostrar gráfico", expanded=False): 
            st.pyplot(fig)
            

        st.title("Selecciona una Magnitud de Completitud (Mc)")
        c1, c2 = st.columns([8, 2])
        with c1:
            celdaSeleccionada = st_mui_table(
                st.session_state.df_mc,
                enablePagination=False,
                customCss=" .MuiTableCell-root { padding: 8px; } .MuiTableCell-head { font-weight: bold; font-size:larger;}",
                size="medium",
                padding="normal",
                showHeaders=True,
                key="mui_table",
                stickyHeader=True,
                paperStyle={"width": '100%', "overflow": 'hidden', "paddingBottom": '1px',
                            "border": '2px solid rgba(224, 224, 224, 1)'},
                showIndex=False,
                enable_sorting=True,
                maxHeight=800,
                return_clicked_cell=True
            )
            if celdaSeleccionada is not None:
                st.session_state.selected_row = celdaSeleccionada.get("row", None)

        with c2:
            if st.session_state.selected_row is not None and st.session_state.df_mc is not None:
                dfSeleccionada = st.session_state.df_mc.iloc[st.session_state.selected_row]
                if st.button("Generar datos"):
                    do_something(dfSeleccionada)
            else:
                st.info("Haz clic en una fila de la tabla para ver el detalle aquí.")


    except Exception as e:
        st.error(f"Error filtrando datos por radio: {e}")

# from tu_modulo import mt  # ajusta el import a donde esté plot_density_map

 
 

st.divider()
if st.button("⬅️ Volver a la página principal"):
    st.switch_page("Seleccionar centro.py")

