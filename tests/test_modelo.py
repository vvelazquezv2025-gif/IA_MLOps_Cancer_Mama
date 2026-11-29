
# ============================================================
# PRUEBAS AUTOMATIZADAS DEL MODELO
# Proyecto: IA_MLOps_Cancer_Mama
# Modelo: Regresion Logistica
# ============================================================

import joblib
import pytest
import numpy as np

from pathlib import Path
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ------------------------------------------------------------
# 1. UBICACION DEL MODELO
# ------------------------------------------------------------

RUTA_MODELO = (
    Path(__file__).resolve().parents[1]
    / "modelo_logistic_regression.joblib"
)


# ------------------------------------------------------------
# 2. CARGAR MODELO ENTRENADO
# ------------------------------------------------------------

@pytest.fixture(scope="module")
def modelo():
    assert RUTA_MODELO.exists(), "No se encontro el archivo del modelo"
    return joblib.load(RUTA_MODELO)


# ------------------------------------------------------------
# 3. PREPARAR DATOS DE PRUEBA
# ------------------------------------------------------------

@pytest.fixture(scope="module")
def datos_prueba():
    datos = load_breast_cancer()

    X_train, X_test, y_train, y_test = train_test_split(
        datos.data,
        datos.target,
        test_size=0.20,
        random_state=42,
        stratify=datos.target
    )

    return X_test, y_test


# ------------------------------------------------------------
# 4. PRUEBA: CARGA DEL MODELO
# ------------------------------------------------------------

def test_carga_modelo(modelo):
    assert modelo is not None


# ------------------------------------------------------------
# 5. PRUEBA: GENERACION DE PREDICCIONES
# ------------------------------------------------------------

def test_generacion_predicciones(modelo, datos_prueba):
    X_test, y_test = datos_prueba
    predicciones = modelo.predict(X_test)

    assert len(predicciones) == len(y_test)


# ------------------------------------------------------------
# 6. PRUEBA: VALIDACION DE CLASES
# ------------------------------------------------------------

def test_clases_predichas(modelo, datos_prueba):
    X_test, y_test = datos_prueba
    predicciones = modelo.predict(X_test)

    assert set(np.unique(predicciones)).issubset({0, 1})


# ------------------------------------------------------------
# 7. PRUEBA: VALIDACION DE PROBABILIDADES
# ------------------------------------------------------------

def test_probabilidades(modelo, datos_prueba):
    X_test, y_test = datos_prueba
    probabilidades = modelo.predict_proba(X_test)

    assert probabilidades.shape == (len(y_test), 2)
    assert np.all(probabilidades >= 0)
    assert np.all(probabilidades <= 1)

    assert np.allclose(
        probabilidades.sum(axis=1),
        1.0
    )


# ------------------------------------------------------------
# 8. PRUEBA: METRICAS DE DESEMPENO
# ------------------------------------------------------------

def test_metricas_desempeno(modelo, datos_prueba):

    X_test, y_test = datos_prueba

    predicciones = modelo.predict(X_test)

    accuracy = accuracy_score(y_test, predicciones)

    # Clase 0 = diagnostico maligno
    precision = precision_score(
        y_test, predicciones, pos_label=0
    )

    recall = recall_score(
        y_test, predicciones, pos_label=0
    )

    f1 = f1_score(
        y_test, predicciones, pos_label=0
    )

    print("\n===== METRICAS DEL MODELO =====")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    # Validar niveles minimos de desempeno
    assert accuracy >= 0.95, "Accuracy inferior al minimo"

    assert precision >= 0.90, "Precision inferior al minimo"

    assert recall >= 0.95, "Recall maligno inferior al minimo"

    assert f1 >= 0.90, "F1-score inferior al minimo"
