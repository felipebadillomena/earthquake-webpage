# app.py
import math
import streamlit as st
import mapTools as mt
import numpy as np
from sklearn.metrics.pairwise import haversine_distances
import numba
import folium
import leafmap.foliumap as leafmap
from haversine import haversine, Unit
from streamlit_folium import st_folium
from folium.plugins import Geocoder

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

def filterAndPlot(open_in_new_page: bool = True):
    # 1) Validar DF
    df = st.session_state.get("df", None)
    if df is None or getattr(df, "empty", True):
        st.warning("Primero sube un archivo con datos antes de filtrar por coordenadas.")
        return

    # 3) Verificar que existe un centro en session_state
    center = st.session_state.get("center")
    if (
        center is None or
        not isinstance(center, (list, tuple)) or
        len(center) != 2
    ):
        st.warning("Selecciona un punto central en el mapa.")
        return

    # 4) Calcular filtrado por radio
    real_m = st.session_state.get("real_m")
    if real_m is None:
        st.error("Falta el valor de radio en metros (real_m).")
        return

    try:
        df_distance = distance_haversine(
            st.session_state.df,
            center[0],
            center[1],
            real_m
        )
    except Exception as e:
        st.error(f"Error calculando distancias: {e}")
        return

    df_en_radio = df_distance[df_distance["distance_m"] <= real_m]
    st.session_state.df_on_radio = df_en_radio

    # 5) Mostrar o navegar
    if st.session_state.df_on_radio is not None and not st.session_state.get("only_update_circle", False):
        if open_in_new_page:
            # Guarda lo necesario en session_state y navega
            st.session_state["plot_ready"] = True
            st.switch_page("pages/plot_map.py")  # <- nombre del archivo en /pages
        else:
            # Mostrar en esta misma página (opcional)
            fig, ax = mt.plot_density_map(st.session_state)
            # st.pyplot(fig)  # si tu función no dibuja sola
    else:
        if st.session_state.get("only_update_circle", False):
            st.info("Círculo actualizado en el mapa (se omitió el resto por clic).")
        elif st.session_state.df_on_radio is None:
            st.info("No hay datos para mostrar.")


def render_map():
    m = folium.Map(location=st.session_state.center, zoom_start=11, control_scale=True, locate_control=True)
    Geocoder(add_marker=False).add_to(m)  # el Geocoder pintará su marker temporal

    if st.session_state.center is not None:
        folium.Circle(
            location=st.session_state.center,
            radius=st.session_state.radius_m,
            fill=True,
            fill_opacity=0.2,
        ).add_to(m)
        folium.Marker(
            location=st.session_state.center,
            tooltip=f"Centro: {st.session_state.center[0]:.6f}, {st.session_state.center[1]:.6f}",
        ).add_to(m)

    with map_container:
        st.write("Haz clic en el mapa o busca con el geocoder para actualizar el centro.")
        out = st_folium(
            m,
            height=520,
            use_container_width=True,
            key="mapa",
            returned_objects=["last_clicked", "all_markers"],  # <- IMPORTANTE
        )
    return out



 

# out = render_map()
def _changed(a, b, tol=1e-6):
    if a is None or b is None:
        return True
    return (abs(a[0] - b[0]) > tol) or (abs(a[1] - b[1]) > tol)
 

st.set_page_config(page_title="Elegir centro", layout="centered")
st.title("Selecciona el centro del radio")

# ===== Estado inicial =====
if "center" not in st.session_state:
    st.session_state.center = None  # Madrid
    #st.session_state.center = [40.4168, -3.7038]  # Madrid
    
if "real_km" not in st.session_state:
    st.session_state.real_km = 100.0  # km por defecto
if "real_m" not in st.session_state:
    st.session_state.real_m = 100000.0  # km por defecto
if "df_on_radio" not in st.session_state:
    st.session_state.df_on_radio = None  # DataFrame filtrado por radio
if "df" not in st.session_state:
    st.session_state.df = None  # DataFrame filtrado por radio
if "only_update_circle" not in st.session_state:
    st.session_state.only_update_circle = False
if 'filtered' not in st.session_state: 
    st.session_state.filtered = False
if 'df_mc' not in st.session_state: 
    st.session_state.df_mc = None
if 'selected_row' not in st.session_state: 
    st.session_state.selected_row = None

# ===== Calcular radio ajustado por latitud =====
if st.session_state.center is not None:
    lat0 = st.session_state.center[0]
    st.session_state.radius_m = mt.map_distance_m(st.session_state.real_km, lat0)

# ===== Mapa Folium =====
# Encapsulamos el mapa en un contenedor para “refrescar” solo esta parte
map_container = st.empty()



# Pintamos el mapa y gestionamos el clic
# Pintamos el mapa y gestionamos la interacción
out = render_map()

# 1) Si se hizo clic en el mapa -> actualizar centro y rerender (solo quedará 1 marker)
if out:
    # 1) Si se usó el Geocoder: toma el ÚLTIMO marker creado en el cliente
    markers = out.get("all_markers")
    if markers:
        last_marker = markers[-1]
        lat, lon = last_marker["lat"], last_marker["lng"]
        new_center = [lat, lon]
        if _changed(new_center, st.session_state.center):
            st.session_state.center = new_center
            st.session_state.radius_m = mt.map_distance_m(st.session_state.real_km, lat)
            st.session_state.only_update_circle = True
            st.rerun()

    # 2) Si hubo clic en el mapa, usa ese punto
    elif out.get("last_clicked"):
        lat = out["last_clicked"]["lat"]
        lon = out["last_clicked"]["lng"]
        st.session_state.center = [lat, lon]
        st.session_state.radius_m = mt.map_distance_m(st.session_state.real_km, lat)
        st.session_state.only_update_circle = True
        st.rerun()


 
 



# ===== Salida solicitada =====
if st.session_state.center is not None:
    st.subheader("📍 Centro ")
  
    st.write(
        f"**Centro:** {st.session_state.center[0]:.6f}, {st.session_state.center[1]:.6f}"
        # f"**Radio (real):** {st.session_state.real_km:.3f} km  •  "
        # f"**Radio (en mapa, ajustado):** {st.session_state.radius_m :.2f} m"
        
    )

# Reset del flag tras completar el ciclo de clic
if st.session_state.only_update_circle:
    st.session_state.only_update_circle = False

