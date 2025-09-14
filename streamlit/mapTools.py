import math
import pandas as pd
import contextily as ctx
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from pyproj import Transformer
from matplotlib.patches import Circle
import contextily as ctx
import folium

def map_distance_m(real_distance_km, lat_deg):
    """
    Calcula la distancia 'en el mapa' (en metros) en EPSG:3857
    para una distancia real dada (en km) a la latitud especificada.
    Usa factor de escala ~ sec(lat) = 1/cos(lat).
    """
    phi = math.radians(lat_deg)
    scale = 1.0 / math.cos(phi)  # ≈ sec(lat)
    return real_distance_km * 1000.0 * scale

# ===== Utilidad para parsear "lat, lon" =====
def parse_latlon(s: str):
    """
    Acepta 'lat, lon' o 'lat lon' (con coma o espacio).
    Devuelve (lat, lon) como float si es válido; si no, lanza ValueError.
    """
    if "," in s:
        parts = s.split(",")
    else:
        parts = s.split()
    if len(parts) != 2:
        raise ValueError("Usa el formato 'lat, lon' (dos números).")
    try:
        lat = float(parts[0].strip())
        lon = float(parts[1].strip())
    except Exception:
        raise ValueError("Lat/Lon deben ser números (p. ej. 40.4168, -3.7038).")
    if not (-90.0 <= lat <= 90.0):
        raise ValueError("Latitud fuera de rango [-90, 90].")
    if not (-180.0 <= lon <= 180.0):
        raise ValueError("Longitud fuera de rango [-180, 180].")
    return lat, lon

# Definir columnas esperadas
COLUMNAS = ["YR", "MO", "DY", "HR", "MI", "SC", "LON", "LAT", "DEP", "MAG"]

def procesar_archivo(uploaded_file):
    """Lee el archivo en formato JUICE y devuelve un DataFrame con columna datetime."""
    df = pd.read_csv(uploaded_file, sep=r"\s+", header=None, names=COLUMNAS)

    # Renombrar columnas de fecha
    df_fecha = df.rename(columns={
        "YR": "year",
        "MO": "month",
        "DY": "day",
        "HR": "hour",
        "MI": "minute",
        "SC": "second"
    })

    # Crear columna datetime
    df["datetime"] = pd.to_datetime(
        df_fecha[["year", "month", "day", "hour", "minute", "second"]],
        errors="coerce"
    )
    return df


def plot_density_map(session, scale: float = 1.0):
    """
    Genera el gráfico KDE + puntos + círculo exacto sobre mapa base.
    El tamaño de la figura se ajusta con `scale`:
        - 1.0 = tamaño normal (10x10)
        - 0.5 = la mitad (5x5)
        - 2.0 = el doble (20x20)
    """
    ss = session  # alias corto

    # Comprobaciones previas
    if ss.get("only_update_circle", False):
        st.info("Círculo actualizado en el mapa (se omitió el resto por clic).")
        return None
    if ss.get("df_on_radio") is None:
        st.info("No hay datos en st.session_state.df_on_radio (se esperan columnas LAT, LON y opcionalmente DEP).")
        return None

    # Datos y centro
    df_en_radio = ss.df_on_radio
    center = ss.center
    lat0, lon0 = center[0], center[1]

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    X, Y = transformer.transform(df_en_radio["LON"].values, df_en_radio["LAT"].values)
    df_en_radio = df_en_radio.copy()
    df_en_radio["X"], df_en_radio["Y"] = X, Y
    x0, y0 = transformer.transform(lon0, lat0)

    # Figura con escala
    base_size = 10
    fig, ax = plt.subplots(figsize=(base_size * scale, base_size * scale))

    # Heatmap KDE (densidad de puntos)
    # Nota: ajusta 'bw_adjust', 'levels' y 'thresh' según densidad de tus datos.
    # sns.kdeplot(
    #     x=df_en_radio["X"], y=df_en_radio["Y"],
    #     fill=True, cmap="hot", bw_adjust=0.5, levels=100, thresh=0.05,
    #     ax=ax, zorder=1
    # )

    # Puntos codificados por DEP (profundidad)
    if "DEP" in df_en_radio.columns:
        sc = ax.scatter(
            df_en_radio["X"], df_en_radio["Y"],
            c=df_en_radio["DEP"], cmap="viridis", s=20, edgecolor="black", linewidth=0.3,
            label="Puntos (color = DEP)", zorder=3
        )
        plt.colorbar(sc, ax=ax, label="Profundidad")
    else:
        ax.scatter(
            df_en_radio["X"], df_en_radio["Y"],
            s=20, edgecolor="black", linewidth=0.3,
            label="Puntos", zorder=3
        )

    # Se recalcula el radio para ajustarlo a la latitud
    ss.radius_m = map_distance_m(st.session_state.real_km, lat0)
    circle = Circle(
        (x0, y0), ss.radius_m,
        facecolor="none", edgecolor="blue",
        linewidth=2, label=f"Radio {ss.radius_m/1000:.0f} km",
        zorder=2
    )
    ax.add_patch(circle)

    # Centro
    ax.plot(
        x0, y0, marker="x", color="blue",
        markersize=10, label=f"Centro ({lat0:.4f}, {lon0:.4f})", zorder=4
    )

    # Límites del plot (margen alrededor del círculo)
    margin = ss.radius_m * 1.15
    ax.set_xlim(x0 - margin, x0 + margin)
    ax.set_ylim(y0 - margin, y0 + margin)

    # Mapa base
    ctx.add_basemap(ax, source=ctx.providers.CartoDB.Positron, crs="EPSG:3857")

    # Ajustes visuales
    ax.set_aspect("equal")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Densidad + Profundidad sobre mapa base")
    ax.legend(loc="upper right")
    plt.tight_layout()

    # Mostrar en Streamlit
    #st.pyplot(fig)

    return fig, ax
 

