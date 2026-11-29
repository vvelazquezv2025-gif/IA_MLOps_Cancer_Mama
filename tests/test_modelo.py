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
    return datos.data[:10]


# ------------------------------------------------------------
# 4. PRUEBA: CARGA DEL MODELO
# ------------------------------------------------------------

def test_carga_modelo(modelo):
    assert modelo is not None


# ------------------------------------------------------------
# 5. PRUEBA: GENERACION DE PREDICCIONES
# ------------------------------------------------------------

def test_generacion_predicciones(modelo, datos_prueba):
    predicciones = modelo.predict(datos_prueba)

    assert len(predicciones) == 10


# ------------------------------------------------------------
# 6. PRUEBA: VALIDACION DE CLASES
# ------------------------------------------------------------

def test_clases_predichas(modelo, datos_prueba):
    predicciones = modelo.predict(datos_prueba)

    assert set(np.unique(predicciones)).issubset({0, 1})


# ------------------------------------------------------------
# 7. PRUEBA: VALIDACION DE PROBABILIDADES
# ------------------------------------------------------------

def test_probabilidades(modelo, datos_prueba):
    probabilidades = modelo.predict_proba(datos_prueba)

    assert probabilidades.shape == (10, 2)
    assert np.all(probabilidades >= 0)
    assert np.all(probabilidades <= 1)

    assert np.allclose(
        probabilidades.sum(axis=1),
        1.0
    )
