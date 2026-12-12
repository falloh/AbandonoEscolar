"""
test_inference.py - Prueba de humo del contrato de inferencia.
Carga modelo_rf.joblib y defaults.json, arma un registro parcial, lo completa
con los valores por defecto, ordena las columnas y aplica el umbral guardado.
"""

import json

import joblib
import pandas as pd

# --- 1. Carga de artefactos -------------------------------------------------
artefacto = joblib.load("modelo_rf.joblib")
with open("defaults.json", encoding="utf-8") as f:
    defaults = json.load(f)

# --- 2. Estructura interna del diccionario ----------------------------------
print("=== Estructura de modelo_rf.joblib ===")
for clave, valor in artefacto.items():
    if clave == "columnas":
        print(f"  {clave!r}: {type(valor).__name__} con {len(valor)} elementos")
    else:
        print(f"  {clave!r}: {type(valor).__name__} -> {valor!r}")

modelo = artefacto["modelo"]
columnas = artefacto["columnas"]
umbral = artefacto["umbral"]

# Consistencia entre el orden guardado y el que exige el modelo
assert list(modelo.feature_names_in_) == columnas, "Orden de columnas distinto"
assert set(defaults) == set(columnas), "defaults.json no cubre las 36 columnas"
print(f"\nfeature_names_in_ coincide con 'columnas' ({len(columnas)} variables)")

# --- 3. Registro parcial (lo que capturaria la web) --------------------------
entrada_parcial = {
    "Curricular units 2nd sem (approved)": 1,
    "Curricular units 2nd sem (grade)": 8.5,
    "Curricular units 1st sem (approved)": 2,
    "Curricular units 1st sem (grade)": 9.0,
    "Tuition fees up to date": 0,
    "Age at enrollment": 24,
}
desconocidas = set(entrada_parcial) - set(columnas)
assert not desconocidas, f"Campos no validos: {desconocidas}"

# --- 4. Fusion con defaults + orden exacto de columnas ----------------------
registro = {**defaults, **entrada_parcial}          # la entrada pisa al default
X_nuevo = pd.DataFrame([registro])[list(modelo.feature_names_in_)]

# --- 5. Prediccion con el umbral guardado -----------------------------------
proba_dropout = float(modelo.predict_proba(X_nuevo)[0, 1])
clase = int(proba_dropout >= umbral)

print("\n=== Prediccion de prueba ===")
print(f"Campos capturados: {len(entrada_parcial)} | completados con defaults: "
      f"{len(columnas) - len(entrada_parcial)}")
print(f"P(Dropout) = {proba_dropout:.4f} | umbral = {umbral}")
print(f"Clase = {clase} -> {'DROPOUT (riesgo de abandono)' if clase else 'NO DROPOUT'}")
