import io
import joblib
import pandas as pd
import streamlit as st
from GenerateModel import train_model, results_to_json
from streamlit import components
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn import metrics

# ===== Helper: pintar resultados guardados o recién entrenados =====
def mostrar_resultados(resultados):
    st.subheader("Resultados")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Accuracy (validación)", f"{resultados.get('validation_accuracy', float('nan')):.4f}")
    with m2:
        st.metric("ROC-AUC (test)", f"{resultados.get('roc_auc', float('nan')):.4f}")
    with m3:
        st.metric("Baseline", f"{resultados.get('baseline', float('nan')):.4f}")

    st.write("**IC95% baseline:**", resultados.get("baseline_CI", "N/D"))
    st.write("**Mejores hiperparámetros:**")
    st.json(resultados.get("best_params", {}))

    # --- Reporte de clasificación (test) ---
    st.write("**Reporte de clasificación (test):**")
    test_report = resultados.get("test_report", None)
    if test_report is not None:
        df_report = pd.DataFrame(test_report).transpose()
        st.dataframe(df_report)

    # --- Matriz de confusión ---
    cm = resultados.get("confusion_matrix", None)
    classes = resultados.get("classes", None)
    if cm is not None and classes is not None:
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
        fig, ax = plt.subplots()
        disp.plot(ax=ax, cmap="Blues")
        with st.expander("**Matriz de confusión:**", expanded=False):
            st.pyplot(fig)

    # --- Importancias ---
    importancias = resultados.get("feature_importances", None)
    if importancias is not None:
        importancias_series = pd.Series(importancias).sort_values(ascending=False)
        st.title("Importancia de cada columna")
        st.dataframe(importancias_series)

    # --- Predicciones de ejemplo ---
    st.subheader("Predicciones de ejemplo")
    modelo = resultados.get("best_model", None)
    if modelo is not None and "df_processed_data" in st.session_state:
        try:
            df_proc = st.session_state.df_processed_data.copy()
            time_cols = ["T_since_last", "T_elapsed_time", "mean_time_between_events", "datetime"]
            for c in time_cols:
                if c in df_proc.columns:
                    df_proc[c] = pd.to_timedelta(df_proc[c], errors="coerce").dt.total_seconds()
            X_sample = df_proc.head(5)
            preds = modelo.predict(X_sample)
            out_df = X_sample.copy()
            out_df["pred"] = preds
            st.dataframe(out_df)
        except Exception as e_pred:
            st.warning(f"No se pudieron generar predicciones de ejemplo: {e_pred}")

    # --- Descarga del modelo ---
    model_bytes = resultados.get("model_pkl", None)
    if model_bytes is not None:
        st.download_button(
            "💾 Descargar modelo (.pkl)",
            data=model_bytes,
            file_name=resultados.get("model_path", output_model),
            mime="application/octet-stream",
            help="Descarga el modelo entrenado serializado."
        )
        # --- Descarga de resultados en .txt ---
    
    txt_bytes = results_to_json(resultados)
    st.download_button(
        "📝 Descargar resultados (.txt)",
        data=txt_bytes,
        file_name="resultados_entrenamiento.txt",
        mime="text/plain",
        help="Descarga un resumen en texto de métricas, hiperparámetros, matriz de confusión e importancias."
    )


st.set_page_config(page_title="Entrenamiento modelo terremotos", layout="wide")
st.title("Entrenamiento de modelo — Terremotos")

# ==========
# 1) Obtener df de la sesión (o permitir subir CSV para crearlo)
# ==========
# ========== 
# 1) Obtener df de la sesión (o permitir subir/reemplazar CSV)
# ==========
if "df_processed_data" not in st.session_state:
    #st.info("No encontré `st.session_state.df_processed_data`. Puedes subir un CSV para cargarlo en sesión.")
    up = st.file_uploader("Sube un CSV procesado", type=["csv"], key="uploader_init")
    if up is not None:
        try:
            df_up = pd.read_csv(up)
            st.session_state.df_processed_data = df_up
            st.session_state.train_result = None  # invalida resultados previos
            st.success(f"CSV cargado a sesión con shape {df_up.shape}.")
        except Exception as e:
            st.error(f"Error leyendo el CSV: {e}")

if "df_processed_data" in st.session_state:
    df = st.session_state.df_processed_data

    st.subheader("Dataset en sesión")
    c1, c2 = st.columns([2, 2])

    # Placeholders
    shape_ph = c1.empty()
    tabla = st.empty()
    download_ph = st.empty()    
    resultados_ph = st.empty() 

    # Render inicial
    shape_ph.write(f"Shape actual: **{df.shape[0]} filas × {df.shape[1]} columnas**")
    tabla.dataframe(df.head(50))

    @st.cache_data
    def df_to_csv_bytes(_df: pd.DataFrame) -> bytes:
        return _df.to_csv(index=False).encode("utf-8")

    with download_ph:
        st.download_button(
            "⬇️ Descargar CSV del dataset",
            data=df_to_csv_bytes(df),
            file_name="df_processed_data.csv",
            mime="text/csv",
            help="Descarga el DataFrame actual de la sesión como CSV.",
            key=f"download_btn_{id(df)}"   # 🔑 clave dinámica
        )

    st.markdown("---")
    st.subheader("Reemplazar dataset")
    enable_replace = st.toggle(
        "Cargar otro CSV y **reemplazar** el dataset actual",
        value=False,
        help="Activa para seleccionar un nuevo CSV. Esto invalidará resultados previos."
    )

    up_replace = st.file_uploader(
        "Sube el nuevo CSV procesado (reemplazará el actual)",
        type=["csv"],
        key="uploader_replace",
        disabled=not enable_replace
    )

    if enable_replace and up_replace is not None:
        try:
            df_new = pd.read_csv(up_replace)

            # Actualiza sesión y resultados
            st.session_state.df_processed_data = df_new
            st.session_state.train_result = None

            # 🔄 Refrescos en el mismo run:
            shape_ph.write(f"Shape actual: **{df_new.shape[0]} filas × {df_new.shape[1]} columnas**")
            tabla.dataframe(df_new.head(50))
            with download_ph:
                st.download_button(
                    "⬇️ Descargar CSV del dataset",
                    data=df_to_csv_bytes(df_new),
                    file_name="df_processed_data.csv",
                    mime="text/csv",
                    help="Descarga el DataFrame actual de la sesión como CSV.",
                    key=f"download_btn_{id(df_new)}"   # 🔑 clave dinámica
                )

            st.success(f"Dataset reemplazado correctamente. Nuevo shape: {df_new.shape}.")

        except Exception as e:
            st.error(f"Error leyendo el CSV nuevo: {e}")

# ==========
# 2) Parámetros del entrenamiento
# ==========
st.subheader("Parámetros de entrenamiento")
col1, col2, col3, col4 = st.columns([1, 1, 1, 2], vertical_alignment="center")

with col1:
    usar_top15 = st.toggle("Usar top 15 features", value=False, help="Si está desactivado, usa todas las variables.")
with col2:
    test_size = st.slider("test_size", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
with col3:
    random_state = st.number_input("random_state", min_value=0, value=25, step=1)
with col4:
    output_model = st.text_input("Nombre de archivo del modelo", value="modelo_terremotos.pkl")

# ==========
# 3) Botón para entrenar y mostrar resultados
# ==========

if st.button("🚀 Entrenar modelo", type="primary", use_container_width=True, disabled=("df_processed_data" not in st.session_state)):
    if "df_processed_data" not in st.session_state:
        st.error("No hay DataFrame en sesión. Sube un CSV o vuelve a inyectar `st.session_state.df_processed_data`.")
    else:
        with st.spinner("Entrenando el modelo..."):
            try:
                resultados = train_model(
                    data=st.session_state.df_processed_data,
                    output_model=output_model,
                    usar_top15=usar_top15,
                    test_size=float(test_size),
                    random_state=int(random_state),
                )
                # Guardamos resultados en sesión
                st.session_state.train_result = resultados
                st.success("¡Entrenamiento completado!")
                # Mostrar resultados recién entrenados
             
            except Exception as e:
                st.exception(e)


#     mostrar_resultados(st.session_state.train_result)
# ========== 5) Zona fija para RESULTADOS (al final) ==========
resultados_ph = st.empty()  

if st.session_state.get("train_result"):
    with resultados_ph.container():
        mostrar_resultados(st.session_state["train_result"])

# ==========
# 4) Tips y validaciones
# ==========
with st.expander("Notas/ayuda"):
    st.markdown(
        """
- Asegúrate de que **`st.session_state.df_processed_data`** contenga el dataset procesado listo para entrenar (mismas columnas/formatos que usa `entrenar_modelo`).
- El pipeline devuelto en `resultados["best_model"]` suele permitir llamar **`predict` directamente sobre un `DataFrame`** sin transformar manualmente (ya incluye los pasos).
- Si tu función `entrenar_modelo` devuelve claves adicionales (p. ej., curvas ROC, importancias, etc.), puedes mostrarlas aquí con `st.pyplot` o tablas.
        """
    )
