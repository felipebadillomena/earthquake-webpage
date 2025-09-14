# pages/plot_map.py
import streamlit as st
import mapTools as mt
import numpy as np
from  EstimateMc import maxc, gft, mbs, emr,mbass
import pandas as pd


EARTH_R = 6371000.0  # metros
def distance_haversine(df, lat0, lon0, radius_m):
    lat1 = np.radians(df['LAT'].to_numpy())
    lon1 = np.radians(df['LON'].to_numpy())
    lat2 = np.radians(lat0)
    lon2 = np.radians(lon0)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat*0.5)**2 + np.cos(lat1)*np.cos(lat2)*(np.sin(dlon*0.5)**2)
    c = 2*np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    dist = EARTH_R * c

    mask = dist <= radius_m
    out = df.loc[mask].copy()
    out['distance_m'] = dist[mask]
    return out

def do_something():
    None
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
    st.number_input(
        "Latitude",
        min_value=-90.0, max_value=90.0,
        key="lat",  # se guarda en session_state
        value=float(st.session_state.center[0]),
    )
with col2:
    st.number_input(
        "Longitude",
        min_value=-180.0, max_value=180.0,
        key="lon",
        value=float(st.session_state.center[1]),
    )

st.session_state.real_km = st.number_input(
    "Radio (km)",
    min_value=0.1, max_value=10000.0,
    value=float(st.session_state.real_km)
)
st.session_state.real_m = st.session_state.real_km * 1000.0

# ==== 3) Botón para filtrar y ver mapa ====
st.divider()
if st.button("Filtrar por coordenadas y radio"):
    # Validaciones mínimas
    if st.session_state.df is None or getattr(st.session_state.df, "empty", True):
        st.warning("Primero sube un archivo con datos.")
        st.stop()

    # Guardar centro en session_state
    st.session_state.center = (st.session_state.lat, st.session_state.lon)
    st.set_page_config(page_title="Mapa filtrado", layout="wide")
    st.title("Terremotos dentro del radio")
    #fig, ax = mt.plot_density_map(st.session_state)


    try:
        # Filtrar por radio (usando la misma función que la página del mapa)
        df_distance = distance_haversine(
            st.session_state.df,
            st.session_state.center[0],
            st.session_state.center[1],
            st.session_state.real_m
        )
        df_en_radio = df_distance[df_distance["distance_m"] <= st.session_state.real_m]
        st.session_state.df_on_radio = df_en_radio
        fig, ax = mt.plot_density_map(st.session_state,1.)
        
        #muestro en streamlit la figura
        num_events = len(st.session_state.df_on_radio) if st.session_state.df_on_radio is not None else 0
        st.write(f"Eventos dentro del radio: {num_events}")

        with st.expander("Mostrar gráfico", expanded=False):
            st.pyplot(fig)

        st.divider()
         
        mbin = 0.1
        magnitudes = st.session_state.df_on_radio["MAG"].values
        resultado_maxc = maxc(magnitudes, mbin)
        mc_maxc = resultado_maxc['Mc']
        resultado_gft = gft(magnitudes, mbin)
        mc_gft = resultado_gft['Mc']
        resultado_mbs = mbs(magnitudes, mbin)
        mc_mbs = resultado_mbs['Mc']
        resultado_emr = emr(magnitudes, mbin)
        mc_emr = resultado_emr['Mc']
        resultado_mbass = mbass(magnitudes, mbin)
        mc_mbass = resultado_mbass[0]

        # Contar eventos por cada Mc
        df = st.session_state.df_on_radio

        # Filtrar por cada Mc y contar
        count_maxc = (df["MAG"] > mc_maxc).sum()
        count_gft = (df["MAG"] > mc_gft).sum()
        count_mbs = (df["MAG"] > mc_mbs).sum()
        count_emr = (df["MAG"] > mc_emr).sum()
        count_mbass = (df["MAG"] > mc_mbass).sum()

        data = {
            'Método': ['maxc', 'gft', 'mbs', 'emr', 'mbass'],
            'Mc': [mc_maxc, mc_gft, mc_mbs, mc_emr, mc_mbass],
            'Num_Events': [count_maxc, count_gft, count_mbs, count_emr, count_mbass]
        }
        df_mc = pd.DataFrame(data)
        st.title("Selecciona una Magnitud de Completitud (Mc)")

        event = st.dataframe(
            df_mc,
            on_select=do_something,
             selection_mode="single-row",
        )
        if len(event.selection['rows']):
            selected_row = event.selection['rows'][0]
            key = df.iloc[selected_row]['Key']
            mc_value = df.iloc[selected_row]['Mc']

            st.session_state['mc_selected'] = {'key': key, 'Mc': mc_value}
            st.success(f"Has seleccionado: **{key}** con valor **{mc_value}**")



    except Exception as e:
        st.error(f"Error filtrando datos por radio: {e}")
# from tu_modulo import mt  # ajusta el import a donde esté plot_density_map

 
 

st.divider()
if st.button("⬅️ Volver a la página principal"):
    st.switch_page("earthquake-app.py")

