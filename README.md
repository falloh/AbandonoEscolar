# 🎓 Predicción de riesgo de deserción estudiantil

Proyecto final de **Fundamentos de Inteligencia Artificial**.
Un modelo de Random Forest que estima la probabilidad de que un estudiante abandone sus estudios, con una interfaz web sencilla hecha en Streamlit.

---

## 1. Descripción del proyecto

La deserción estudiantil es un problema importante en la educación superior. Este proyecto entrena un modelo de clasificación que, a partir de datos académicos, económicos y personales de un estudiante, predice si está en **riesgo de deserción** (`Dropout`) o si es probable que **permanezca** (graduado o aún inscrito).

**Conjunto de datos:** `data.csv`, tomado del repositorio UCI Machine Learning:
*Predict Students' Dropout and Academic Success* (Realinho, Vieira Martins, Machado y Baptista, 2021).

- 4,424 registros y 36 variables predictoras.
- El objetivo original tiene 3 clases (`Dropout`, `Enrolled`, `Graduate`). Aquí se convirtió en binario: **1 = Dropout** (1,421 casos) y **0 = No Dropout** (3,003 casos, que agrupa `Enrolled` y `Graduate`).
- Enlace: https://archive.ics.uci.edu/dataset/697 (DOI: 10.24432/C5MC89)

---

## 2. Estructura del proyecto

```
proyecto/
├── data.csv            # Datos originales (UCI), separados por ";"
├── train.py            # Entrena, compara modelos y exporta los artefactos
├── run_log.txt         # Salida de consola de train.py
├── modelo_rf.joblib    # Random Forest + lista de columnas + umbral (0.50)
├── defaults.json       # Valor por defecto de cada una de las 36 columnas
├── test_inference.py   # Prueba rápida de que el modelo carga y predice
├── app.py              # Interfaz web en Streamlit
├── requirements.txt    # Librerías necesarias con sus versiones
└── README.md           # Este archivo
```

| Archivo | Para qué sirve |
|---|---|
| `data.csv` | Datos de 4,424 estudiantes. Es la entrada de `train.py`. |
| `train.py` | Limpia los datos, divide 80/20, hace validación cruzada, ajusta hiperparámetros, elige el umbral y guarda el modelo. |
| `run_log.txt` | Registro de una ejecución completa de `train.py`, para consultar resultados sin volver a entrenar. |
| `modelo_rf.joblib` | Diccionario con el modelo (`modelo`), el orden de las columnas (`columnas`) y el umbral de decisión (`umbral`). |
| `defaults.json` | Valores por defecto (moda o mediana del conjunto de entrenamiento) para los campos que la web no pide. |
| `test_inference.py` | Comprueba que los artefactos son coherentes y hace una predicción de ejemplo. |
| `app.py` | Formulario web que arma el registro de 36 columnas y muestra la probabilidad de deserción. |
| `requirements.txt` | Dependencias para reproducir el entorno. |

---

## 3. Instalación y ejecución (Windows)

Se recomienda **Python 3.11 o superior**. Abre una terminal en la carpeta del proyecto.

### Paso 1. Crear y activar el entorno virtual

En **CMD** (Símbolo del sistema):

```bat
python -m venv venv
venv\Scripts\activate
```

En **PowerShell**:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

> Si PowerShell bloquea el script, ejecuta una vez
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` y vuelve a intentar.

Sabrás que está activo porque verás `(venv)` al inicio de la línea.

### Paso 2. Instalar las dependencias

```bat
pip install -r requirements.txt
```

### Paso 3. (Opcional) Volver a entrenar el modelo

Solo es necesario si no tienes `modelo_rf.joblib` y `defaults.json`, o si quieres reproducir el entrenamiento. Requiere `data.csv` en la misma carpeta y tarda unos minutos.

```bat
python train.py
```

### Paso 4. Ejecutar la prueba de inferencia

```bat
python test_inference.py
```

Si todo está bien, imprime la estructura del modelo y una predicción de prueba (P(Dropout) y la clase resultante).

### Paso 5. Levantar la interfaz web

```bat
streamlit run app.py
```

Se abrirá el navegador en `http://localhost:8501`. Para detener la app, presiona `Ctrl + C` en la terminal.

> `app.py`, `modelo_rf.joblib` y `defaults.json` deben estar en la misma carpeta.

---

## 4. Resultados del modelo

Evaluación final en el conjunto de prueba (885 estudiantes, 20 % de los datos, umbral 0.50). La clase positiva es **Dropout**.

| Modelo | Exactitud | Precisión | Recall | F1 |
|---|---:|---:|---:|---:|
| **Random Forest ajustado** | 88.02 % | 82.48 % | **79.58 %** | **81.00 %** |
| Gradient Boosting ajustado | 87.80 % | 85.48 % | 74.65 % | 79.70 % |
| Regresión Logística | 88.59 % | 88.94 % | 73.59 % | 80.54 % |
| Árbol de Decisión | 79.66 % | 66.77 % | 72.89 % | 69.70 % |

**Matriz de confusión del Random Forest** (filas = real, columnas = predicho):

|  | Predice No Dropout | Predice Dropout |
|---|---:|---:|
| **Real No Dropout** | 553 | 48 |
| **Real Dropout** | 58 | 226 |

### ¿Por qué Random Forest?

- Obtuvo el **mejor F1 (81.00 %)** y el **mejor recall (79.58 %)** de los cuatro modelos. En este problema, dejar pasar a un estudiante que sí desertará (falso negativo) es más costoso que revisar a uno que no lo hará.
- Su exactitud (**88.02 %**) es prácticamente igual a la de la Regresión Logística (88.59 %), que gana por poco en exactitud y precisión, pero detecta menos desertores (73.59 % de recall).
- Supera claramente a un Árbol de Decisión individual (79.66 % de exactitud).
- Se ajustó con `GridSearchCV` (200 árboles, `class_weight="balanced"`, sin límite de profundidad) y el umbral 0.50 se eligió por validación cruzada **sin usar el conjunto de prueba**.

### Variables más influyentes (Random Forest)

| # | Variable | Importancia |
|---|---|---:|
| 1 | Unidades curriculares aprobadas, 2.º semestre | 15.78 % |
| 2 | Promedio de calificaciones, 2.º semestre | 11.40 % |
| 3 | Unidades curriculares aprobadas, 1.er semestre | 8.64 % |
| 4 | Promedio de calificaciones, 1.er semestre | 6.79 % |
| 5 | Pagos de matrícula al corriente | 5.92 % |

El rendimiento académico de los dos primeros semestres pesa mucho más que cualquier otra variable. Gradient Boosting coincide: su variable principal también es las unidades aprobadas del 2.º semestre.

---

## 5. Casos de prueba para demostración

En el archivo `casos_de_prueba.docx` hay 3 escenarios con los valores exactos a ingresar en la interfaz: un estudiante sin riesgo, uno con alto riesgo y una prueba de validación de error.

---

## 6. Alcance y limitaciones

- **Cuándo usarlo:** el modelo está pensado para evaluar el riesgo **una vez que ya existen las calificaciones del 1.º y 2.º semestre**, porque esas variables son las más importantes. No sirve como alerta temprana antes de que el estudiante curse esos semestres.
- **Campos opcionales:** la interfaz solo pide los datos principales. Lo que no se captura (sección "Más datos") se completa con los valores de `defaults.json` (moda o mediana del entrenamiento). Mientras más campos se llenen con datos reales, más confiable será la estimación.
- **No es perfecto:** en la prueba, el modelo dejó pasar 58 de 284 desertores reales (falsos negativos) y marcó en riesgo a 48 estudiantes que no desertaron (falsos positivos).
- **Datos limitados:** los datos provienen de una sola institución portuguesa; los códigos de carrera, modo de admisión y contexto económico corresponden a ese entorno. No se ha validado con otras poblaciones.
- **Herramienta de apoyo:** el resultado es una probabilidad estadística con fines académicos. **No sustituye la valoración de una persona** ni debe usarse para tomar decisiones sobre un estudiante por sí sola.

---

## Referencia

Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89
