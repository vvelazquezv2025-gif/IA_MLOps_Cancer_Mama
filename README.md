# IA_MLOps_Cancer_Mama
Solución de IA con MLOps, GitOps, monitoreo y Responsible AI.


# IA_MLOps_Cancer_Mama

## Solución de Inteligencia Artificial con MLOps, GitOps, Monitoreo y Responsible AI

### 1. Descripción del proyecto

Este proyecto desarrolla una solución de Inteligencia Artificial para la clasificación de tumores de mama, utilizando técnicas de Machine Learning y prácticas de MLOps y GitOps.

El objetivo es construir un modelo que permita clasificar tumores como benignos o malignos, integrando mecanismos de validación, automatización y control de calidad.

### 2. Objetivo

Desarrollar e implementar un modelo de clasificación mediante Regresión Logística, incorporando prácticas de automatización y validación continua que permitan fortalecer la confiabilidad y reproducibilidad del proyecto.

### 3. Tecnologías utilizadas

- Python
- Scikit-learn
- NumPy
- Joblib
- Pytest
- GitHub
- GitHub Actions

### 4. Datos utilizados

Se utiliza el conjunto de datos Breast Cancer Wisconsin disponible en Scikit-learn.

Características:
- 569 registros.
- 30 variables predictoras.
- Dos clases: benigno y maligno.

### 5. Modelo de Machine Learning

Se implementó un modelo de Regresión Logística mediante un Pipeline que integra:

1. Estandarización de variables con StandardScaler.
2. Clasificación mediante LogisticRegression.

El modelo entrenado se almacena mediante Joblib en el archivo:

`modelo_logistic_regression.joblib`

### 6. Integración continua y GitOps

El proyecto utiliza GitHub como repositorio de control de versiones y GitHub Actions para ejecutar pruebas automatizadas.

Cada actualización del código permite verificar que el modelo conserve las condiciones de funcionamiento y desempeño establecidas.

### 7. Pruebas automatizadas

Se implementaron cinco pruebas utilizando Pytest:

| Prueba | Descripción |
|---|---|
| test_carga_modelo | Verifica la carga del modelo. |
| test_generacion_predicciones | Comprueba la generación de predicciones. |
| test_clases_predichas | Valida las clases generadas. |
| test_probabilidades | Comprueba las probabilidades de clasificación. |
| test_metricas_desempeno | Evalúa las métricas de desempeño. |

**Resultado:** 5 de 5 pruebas aprobadas en GitHub Actions.

### 8. Métricas de desempeño

Se incorporaron las siguientes métricas para evaluar la calidad del modelo:

- Accuracy: proporción de predicciones correctas.
- Precision: confiabilidad de las predicciones positivas.
- Recall: capacidad de identificar los casos positivos.
- F1-score: equilibrio entre Precision y Recall.

Se establecieron umbrales mínimos de aceptación:

| Métrica | Umbral |
|---|---:|
| Accuracy | 0.95 |
| Precision | 0.90 |
| Recall | 0.95 |
| F1-score | 0.90 |

Se presta especial atención al Recall de la clase maligna.

### 9. Monitoreo y Responsible AI

El proyecto considera la importancia de mantener un modelo confiable mediante prácticas de validación, seguimiento del desempeño y evaluación de riesgos.

En el contexto de la clasificación de cáncer de mama, es fundamental considerar los errores de clasificación y la necesidad de supervisión humana.

El modelo tiene fines académicos y experimentales. No debe utilizarse como herramienta de diagnóstico médico.

### 10. Estructura del proyecto

```text
IA_MLOps_Cancer_Mama/
│
├── .github/
│   └── workflows/
│
├── tests/
│   └── test_modelo.py
│
├── modelo_logistic_regression.joblib
├── requirements.txt
└── README.md
```

### 11. Instalación y ejecución

Instalar las dependencias:

```bash
pip install -r requirements.txt
```

Ejecutar las pruebas automatizadas:

```bash
pytest -v
```

### 12. Conclusión

Este proyecto integra técnicas de Machine Learning con prácticas de MLOps y GitOps para fortalecer el ciclo de vida de un modelo de Inteligencia Artificial.

La automatización de pruebas mediante GitHub Actions permite verificar la integridad del modelo y establecer criterios mínimos de desempeño.

Se establece una base para futuras mejoras relacionadas con monitoreo, trazabilidad, escalabilidad y Responsible AI.


