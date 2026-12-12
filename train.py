"""
train.py - Entrenamiento final del proyecto de Fundamentos de Inteligencia Artificial
Dataset: UCI "Predict Students' Dropout and Academic Success" (data.csv)

Objetivo: predecir abandono escolar (1 = Dropout, 0 = No Dropout).

Flujo:
  1. Carga y limpieza (nombres de columnas, binarizacion del Target)
  2. Particion 80/20 estratificada (random_state=42)
  3. Validacion cruzada estratificada (5 pliegues) en entrenamiento
  4. Ajuste de hiperparametros de Random Forest (GridSearchCV)
  5. Fijacion del umbral de decision por validacion cruzada (sin tocar el test)
  6. Boosting (GradientBoostingClassifier) bajo las mismas condiciones
  7. Comparacion final en el conjunto de prueba
  8. Exportacion de artefactos: modelo_rf.joblib y defaults.json
"""

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
MIN_ACC = 0.80                      # restriccion: exactitud minima
THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50]
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
METRICS = ["accuracy", "precision", "recall", "f1"]


# ----------------------------------------------------------------------------
# 1. Carga y limpieza
# ----------------------------------------------------------------------------
# utf-8-sig quita el BOM que trae el archivo al inicio
df = pd.read_csv("data.csv", sep=";", encoding="utf-8-sig")

# Eliminar espacios/tabuladores/comillas en nombres (ej. "Daytime/evening attendance\t")
df.columns = df.columns.str.strip()

# Binarizar objetivo: 1 = Dropout, 0 = Graduate + Enrolled
df["Target"] = (df["Target"].str.strip() == "Dropout").astype(int)

X = df.drop(columns="Target")
y = df["Target"]
FEATURES = list(X.columns)
print(f"Registros: {len(df)} | Columnas predictoras: {len(FEATURES)}")
print(f"Dropout (1): {y.sum()} | No Dropout (0): {(y == 0).sum()}")

# ----------------------------------------------------------------------------
# 2. Particion estratificada 80/20
# ----------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED)
print(f"Entrenamiento: {len(X_train)} | Prueba: {len(X_test)}\n")


def metricas(y_true, y_pred):
    """Las 4 metricas del proyecto (clase positiva = Dropout)."""
    return {
        "Exactitud": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
    }


def pct(d):
    return {k: round(v * 100, 2) for k, v in d.items()}


# ----------------------------------------------------------------------------
# 3. Validacion cruzada estratificada (5 pliegues) - modelos base
# ----------------------------------------------------------------------------
base_models = {
    "Random Forest (base, 200 arboles)": RandomForestClassifier(
        n_estimators=200, random_state=SEED, n_jobs=-1),
    "Regresion Logistica": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)),
    "Arbol de Decision": DecisionTreeClassifier(random_state=SEED),
    "Gradient Boosting (base)": GradientBoostingClassifier(random_state=SEED),
}

print("=== 3. VALIDACION CRUZADA 5 PLIEGUES (entrenamiento, umbral 0.50) ===")
cv_rows = []
for name, model in base_models.items():
    res = cross_validate(model, X_train, y_train, cv=CV, scoring=METRICS,
                         n_jobs=-1)
    row = {"Modelo": name}
    for m, label in zip(METRICS, ["Exactitud", "Precision", "Recall", "F1"]):
        s = res[f"test_{m}"]
        row[label] = f"{s.mean()*100:.2f} ± {s.std()*100:.2f}"
    cv_rows.append(row)
cv_table = pd.DataFrame(cv_rows)
print(cv_table.to_string(index=False), "\n")


# ----------------------------------------------------------------------------
# 4. Ajuste de hiperparametros (criterio: max F1 con exactitud CV >= 80%)
# ----------------------------------------------------------------------------
def refit_restringido(cv_results):
    """Elige el indice con mayor F1 medio entre las combinaciones cuya
    exactitud media >= MIN_ACC. Si ninguna cumple, usa la de mayor exactitud."""
    acc = np.array(cv_results["mean_test_accuracy"])
    f1 = np.array(cv_results["mean_test_f1"])
    validos = np.where(acc >= MIN_ACC)[0]
    if len(validos) == 0:
        return int(acc.argmax())
    return int(validos[f1[validos].argmax()])


def buscar(modelo, grid, nombre):
    t0 = time.time()
    gs = GridSearchCV(modelo, grid, cv=CV, n_jobs=-1,
                      scoring={m: m for m in METRICS}, refit=refit_restringido)
    gs.fit(X_train, y_train)
    i = gs.best_index_
    print(f"[{nombre}] mejores parametros: {gs.best_params_}")
    print(f"   CV -> Exactitud {gs.cv_results_['mean_test_accuracy'][i]*100:.2f} | "
          f"Recall {gs.cv_results_['mean_test_recall'][i]*100:.2f} | "
          f"F1 {gs.cv_results_['mean_test_f1'][i]*100:.2f} "
          f"({time.time()-t0:.0f}s)")
    return gs


print("=== 4. AJUSTE DE HIPERPARAMETROS ===")
rf_grid = {
    "n_estimators": [200, 400],
    "max_depth": [None, 10, 20],
    "min_samples_leaf": [1, 2, 4],
    "class_weight": [None, "balanced"],
}
gs_rf = buscar(RandomForestClassifier(random_state=SEED, n_jobs=-1),
               rf_grid, "Random Forest")

gb_grid = {
    "n_estimators": [100, 200],
    "learning_rate": [0.05, 0.1],
    "max_depth": [2, 3, 4],
    "subsample": [0.8, 1.0],
}
gs_gb = buscar(GradientBoostingClassifier(random_state=SEED),
               gb_grid, "Gradient Boosting")
print()


# ----------------------------------------------------------------------------
# 5. Umbral de decision por validacion cruzada (solo con datos de entrenamiento)
# ----------------------------------------------------------------------------
def elegir_umbral(modelo, nombre):
    """Probabilidades fuera de pliegue (out-of-fold) -> evalua cada umbral.
    Se elige el de mayor F1 con exactitud >= MIN_ACC."""
    proba = cross_val_predict(modelo, X_train, y_train, cv=CV,
                              method="predict_proba", n_jobs=-1)[:, 1]
    filas = []
    for t in THRESHOLDS:
        m = metricas(y_train, (proba >= t).astype(int))
        filas.append({"Umbral": t, **m})
    tabla = pd.DataFrame(filas)
    validos = tabla[tabla["Exactitud"] >= MIN_ACC]
    if validos.empty:
        validos = tabla
    mejor = float(validos.loc[validos["F1"].idxmax(), "Umbral"])
    print(f"--- Umbral CV: {nombre} ---")
    print((tabla.set_index("Umbral") * 100).round(2).to_string())
    print(f"=> Umbral elegido: {mejor}\n")
    return mejor, tabla


print("=== 5. FIJACION DEL UMBRAL (CV sobre entrenamiento) ===")
rf_best = gs_rf.best_estimator_
gb_best = gs_gb.best_estimator_
thr_rf, thr_tabla_rf = elegir_umbral(rf_best, "Random Forest ajustado")
thr_gb, thr_tabla_gb = elegir_umbral(gb_best, "Gradient Boosting ajustado")


# ----------------------------------------------------------------------------
# 6-7. Evaluacion final en prueba (885 registros)
# ----------------------------------------------------------------------------
print("=== 6. EVALUACION FINAL EN PRUEBA ===")
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
dt = DecisionTreeClassifier(random_state=SEED)

finales = {
    f"Random Forest ajustado (umbral {thr_rf:.2f})": (rf_best, thr_rf),
    f"Gradient Boosting ajustado (umbral {thr_gb:.2f})": (gb_best, thr_gb),
    "Regresion Logistica (umbral 0.50)": (lr, 0.50),
    "Arbol de Decision (umbral 0.50)": (dt, 0.50),
}

resultados, matrices = [], {}
for name, (model, thr) in finales.items():
    model.fit(X_train, y_train)          # los RF/GB ya estan ajustados; se reentrena igual
    pred = (model.predict_proba(X_test)[:, 1] >= thr).astype(int)
    resultados.append({"Modelo": name, **pct(metricas(y_test, pred))})
    matrices[name] = confusion_matrix(y_test, pred)

res_df = pd.DataFrame(resultados)
print(res_df.to_string(index=False), "\n")

print("Matrices de confusion (filas = real [No Dropout, Dropout]; "
      "columnas = predicho):")
for name, cm in matrices.items():
    tn, fp, fn, tp = cm.ravel()
    print(f"\n{name}\n   TN={tn}  FP={fp}\n   FN={fn}  TP={tp}")

print("\n=== Top 5 variables mas importantes ===")
for nombre, mdl in [("Random Forest ajustado", rf_best),
                    ("Gradient Boosting ajustado", gb_best)]:
    imp = pd.Series(mdl.feature_importances_, index=FEATURES)
    print(f"\n{nombre}")
    print((imp.nlargest(5) * 100).round(2).astype(str).add("%").to_string())


# ----------------------------------------------------------------------------
# 8. Exportacion de artefactos
# ----------------------------------------------------------------------------
# Modelo final: Random Forest ajustado, entrenado SOLO con el conjunto de
# entrenamiento (mismo modelo que se evaluo en prueba).
joblib.dump({
    "modelo": rf_best,
    "columnas": FEATURES,          # orden exacto de las 36 columnas
    "umbral": thr_rf,
}, "modelo_rf.joblib")

# Valores por defecto para campos que no se capturan en la web.
# Variables con pocos valores (codigos/categorias/binarias) -> moda;
# variables continuas o con muchos valores distintos -> mediana.
defaults = {}
for col in FEATURES:
    serie = X_train[col]
    es_continua = (serie.dtype == float) or (serie.nunique() > 20)
    if es_continua:
        v = serie.median()
    else:
        v = serie.mode().iloc[0]
    defaults[col] = v.item() if hasattr(v, "item") else v

with open("defaults.json", "w", encoding="utf-8") as f:
    json.dump(defaults, f, ensure_ascii=False, indent=2)

print(f"\nGuardados: modelo_rf.joblib ({len(FEATURES)} columnas, umbral {thr_rf}) "
      f"y defaults.json ({len(defaults)} campos)")
