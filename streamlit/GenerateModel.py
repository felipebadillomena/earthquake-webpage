import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
import json
def train_model(
    data =None,
    output_model="rf_30d_earthquake.pkl",
    usar_top15=False,
    test_size=0.2,
    random_state=15
):
    """
    Entrena un modelo RandomForest para clasificación de terremotos y devuelve resultados + el .pkl.
    """
    
    # 1. Cargar datos
      # 1. Cargar datos
    if data is not None:
        df = data.copy()
    else:
        raise ValueError("Error: data must be provided as a DataFrame.")
     

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    # # 🔹 Convertir columnas de tiempo a segundos
    # time_cols = ["T_since_last", "T_elapsed_time", "mean_time_between_events"]
    # for c in time_cols:
    #     if c in df.columns:
    #         df[c] = pd.to_timedelta(df[c], errors="coerce").dt.total_seconds()
    # 2. Definir columnas
    all_feature_cols = [
        'LAT', 'LON', 'rolling_mean_depth_30_days',
        'MAG', 'T_since_last', 'b_value', 'b_i_2', 'b_i_2_4',
        'b_i_4_6', 'b_i_6_8', 'b_i_8_10',
        'max_mag_last_week', 'std_mag_30_days', 'sum_mean_square_deviation',
        'delta_M', 'T_elapsed_time', 'mean_time_between_events',
        'coefficient_of_variation', 'sqrt_E_sum', 'earthquakes_last_30_days'
    ]
    #Del paper
    top15_cols = [
        'earthquakes_last_30_days', 'rolling_mean_depth_30_days', 'sqrt_E_sum',
        'std_mag_30_days', 'T_elapsed_time', 'coefficient_of_variation', 'b_value',
        'delta_M', 'sum_mean_square_deviation', 'max_mag_last_week',
        'b_i_8_10', 'LON', 'b_i_6_8', 'LAT'
    ]
    #Mias, obtenidas cogiendo las mejores
    top15_cols =     ['earthquakes_last_30_days',
    'rolling_mean_depth_30_days',
    'std_mag_30_days',
    'max_mag_last_week',
    'mean_time_between_events',
    'T_elapsed_time',
    'sqrt_E_sum',
    'coefficient_of_variation',
    'delta_M',
    'sum_mean_square_deviation',
    'b_value',
    'LAT',
    'LON',
    'T_since_last',
    'b_i_2']
    

    feature_cols = top15_cols if usar_top15 else all_feature_cols
    X = df[feature_cols]
    y = df["mag_class"].astype('category')

    # 3. Separar train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=True, random_state=random_state
    )

    # 4. Preprocesamiento + modelo
    num_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocess = ColumnTransformer(
        transformers=[("num", num_transformer, feature_cols)],
        remainder="drop"
    )

    pipe = Pipeline(steps=[
        ("prep", preprocess),
        ("rf", RandomForestClassifier(
            criterion="gini",
            max_features="sqrt",
            random_state=random_state,
            n_jobs=-1
        ))
    ])

    # 5. GridSearchCV
    # param_grid = {
    #     "rf__n_estimators": [100, 200, 500],
    #     "rf__max_depth": [None, 10, 20, 30],
    #     "rf__min_samples_split": [2, 5, 10],
    #     "rf__min_samples_leaf": [1, 2, 4],
    #     "rf__bootstrap": [True, False],
    # }
    param_grid = {
        "rf__n_estimators": [100],
        "rf__max_depth": [ None,10],
        "rf__min_samples_split": [2,5],
        "rf__min_samples_leaf": [1,2],
        "rf__bootstrap": [False],
    }

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=3,
        scoring="accuracy",
        n_jobs=-1,
        verbose=2
    )
    grid.fit(X_train, y_train)

    # 6. Evaluación
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)

    test_report = classification_report(y_test, y_pred, digits=4, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=best_model.classes_)
    y_proba = best_model.predict_proba(X_test)
    auc = roc_auc_score(y_test, y_proba, multi_class="ovr")

    baseline = y_test.value_counts(normalize=True).max()
    se = np.sqrt(baseline * (1 - baseline) / len(y_test))
    ci_low, ci_high = baseline - 1.96 * se, baseline + 1.96 * se

    # 🔹 Importancia de características
    rf_model = best_model.named_steps["rf"]
    feature_importances = pd.Series(
        rf_model.feature_importances_,
        index=feature_cols
    ).sort_values(ascending=False)

    # 7. Guardar modelo y leerlo como binario
    joblib.dump(best_model, output_model)
    with open(output_model, "rb") as f:
        model_bytes = f.read()

    return {
        "best_model": best_model,             # objeto entrenado en memoria
        "best_params": grid.best_params_,
        "validation_accuracy": grid.best_score_,
        "test_report": test_report,
        "confusion_matrix": cm,
        "roc_auc": auc,
        "baseline": baseline,
        "baseline_CI": (ci_low, ci_high),
        "model_path": output_model,
        "model_pkl": model_bytes,              # contenido binario del .pkl
        "classes":best_model.classes_,
        "feature_importances": feature_importances.to_dict()  # 🔹 añadido

    }

def results_to_json(resultados: dict) -> bytes:
    """
    Devuelve un .txt (bytes) con los principales resultados del entrenamiento.
    Excluye objetos no serializables como el modelo en memoria y el pkl.
    """
    # Copia segura
    r = dict(resultados)

    # Quita campos no textuales
    r.pop("best_model", None)
    r.pop("model_pkl", None)

    # Normaliza estructuras típicas
    # - Matriz de confusión a lista
    if "confusion_matrix" in r and hasattr(r["confusion_matrix"], "tolist"):
        r["confusion_matrix"] = r["confusion_matrix"].tolist()
    # - Clases a lista
    if "classes" in r and hasattr(r["classes"], "tolist"):
        r["classes"] = r["classes"].tolist()

    # Serie/dict de importancias: ya viene como dict desde train_model
    # - test_report: dict de classification_report ya es serializable
    # - baseline_CI: tuple -> se serializa como lista

    # Serializador por defecto para cualquier otro tipo raro
    def _fallback(o):
        # Pandas
        if hasattr(o, "to_dict"):
            return o.to_dict()
        # NumPy-like
        if hasattr(o, "tolist"):
            return o.tolist()
        # Stringify último recurso
        return str(o)

    texto = []
    texto.append("=== RESULTADOS DEL ENTRENAMIENTO ===")
    texto.append("")
    texto.append(f"Mejores hiperparámetros: {json.dumps(r.get('best_params', {}), ensure_ascii=False)}")
    texto.append(f"Accuracy (validación CV): {r.get('validation_accuracy', float('nan'))}")
    texto.append(f"ROC-AUC (test): {r.get('roc_auc', float('nan'))}")
    texto.append(f"Baseline: {r.get('baseline', float('nan'))}")
    texto.append(f"IC95% baseline: {r.get('baseline_CI', 'N/D')}")
    texto.append(f"Ruta del modelo (.pkl): {r.get('model_path', 'N/D')}")
    texto.append("")

    texto.append("=== MATRIZ DE CONFUSIÓN ===")
    texto.append(json.dumps(r.get("confusion_matrix", []), ensure_ascii=False, indent=2, default=_fallback))
    texto.append("")

    texto.append("=== CLASES ===")
    texto.append(json.dumps(r.get("classes", []), ensure_ascii=False, default=_fallback))
    texto.append("")

    texto.append("=== IMPORTANCIAS DE FEATURES ===")
    texto.append(json.dumps(r.get("feature_importances", {}), ensure_ascii=False, indent=2, default=_fallback))
    texto.append("")

    texto.append("=== REPORTE DE CLASIFICACIÓN (TEST) ===")
    texto.append(json.dumps(r.get("test_report", {}), ensure_ascii=False, indent=2, default=_fallback))
    texto.append("")

    # Devuelve bytes para st.download_button
    return "\n".join(texto).encode("utf-8")
