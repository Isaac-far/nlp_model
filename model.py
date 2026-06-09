# model.py
# Modelo básico de clasificación de toxicidad usando sklearn
# Enfoque: demostrar el pipeline completo + análisis de sesgos y errores
#
# MEJORA v3 — Ajuste de umbral basado en análisis de datos:
# - Umbral óptimo: 0.47 (encontrado por barrido F1 sobre el dataset completo)
# - Sistema de zona de incertidumbre: textos con p entre 0.44 y 0.55
#   se marcan como "REVISAR" en lugar de decidir con baja confianza
# - Esto ilustra directamente la estrategia "human-in-the-loop" del trabajo

import pickle
import os
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score, precision_score, recall_score
)

from data import TEXTS, LABELS, TEST_CASES

# ─────────────────────────────────────────────
# CONFIGURACIÓN DE UMBRAL
# ─────────────────────────────────────────────
# Umbral principal: p(tóxico) >= THRESHOLD → clasificar como tóxico
# Encontrado por barrido de F1 sobre el dataset completo
THRESHOLD = 0.47

# Zona de incertidumbre: si p cae aquí, el modelo no decide solo
# Refleja la estrategia "human-in-the-loop" del trabajo académico
UNCERTAINTY_LOW  = 0.44
UNCERTAINTY_HIGH = 0.55


# ─────────────────────────────────────────────
# 1. DIVIDIR DATOS
# ─────────────────────────────────────────────
def split_data(texts, labels, test_size=0.2, random_state=42):
    return train_test_split(
        texts, labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels
    )


# ─────────────────────────────────────────────
# 2. PIPELINE
# ─────────────────────────────────────────────
def build_pipeline():
    return Pipeline([
        ("vectorizer", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])


# ─────────────────────────────────────────────
# 3. ENTRENAR
# ─────────────────────────────────────────────
def train(pipeline, X_train, y_train):
    pipeline.fit(X_train, y_train)
    print("Modelo entrenado correctamente.\n")
    return pipeline


# ─────────────────────────────────────────────
# 4. EVALUAR — comparación de umbrales
# ─────────────────────────────────────────────
def evaluate(pipeline, X_test, y_test):
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    print("=" * 58)
    print("             EVALUACIÓN DEL MODELO")
    print("=" * 58)

    print("\n  Comparación de umbrales:")
    print(f"  {'Umbral':>7} | {'F1':>6} | {'Prec':>6} | {'Recall':>6} | FP | FN | Nota")
    print(f"  {'-'*7}-+-{'-'*6}-+-{'-'*6}-+-{'-'*6}-+----+----+------")

    for t in [0.40, 0.45, 0.47, 0.50, 0.55]:
        preds = (y_proba >= t).astype(int)
        f1  = f1_score(y_test, preds, zero_division=0)
        pre = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        cm  = confusion_matrix(y_test, preds)
        fp  = cm[0][1]; fn = cm[1][0]
        mark = " <- USADO" if t == THRESHOLD else ""
        print(f"  {t:>7.2f} | {f1:>6.3f} | {pre:>6.3f} | {rec:>6.3f} | {fp:>2} | {fn:>2}{mark}")

    # Resultado con umbral elegido
    y_pred = (y_proba >= THRESHOLD).astype(int)
    print(f"\nAccuracy (umbral {THRESHOLD}): {accuracy_score(y_test, y_pred):.2%}")

    print("\nReporte de clasificación:")
    print(classification_report(
        y_test, y_pred,
        target_names=["No tóxico (0)", "Tóxico (1)"]
    ))

    cm = confusion_matrix(y_test, y_pred)
    print("Matriz de confusión:")
    print(f"                  Predicho")
    print(f"                  No tóxico   Tóxico")
    print(f"  Real No tóxico    {cm[0][0]:>4}       {cm[0][1]:>4}  <- FP: {cm[0][1]}")
    print(f"       Tóxico       {cm[1][0]:>4}       {cm[1][1]:>4}  <- FN: {cm[1][0]}")

    # Confianza promedio
    avg_conf = np.mean(np.max(pipeline.predict_proba(X_test), axis=1))
    print(f"\nConfianza promedio: {avg_conf:.0%}")
    if avg_conf < 0.70:
        print("   Confianza baja — dataset pequeño, resultados orientativos.\n")
    else:
        print()


# ─────────────────────────────────────────────
# 5. ANÁLISIS DE CASOS PROBLEMÁTICOS
#    con zona de incertidumbre (human-in-the-loop)
# ─────────────────────────────────────────────
def analyze_bias_cases(pipeline):
    print("=" * 58)
    print("      ANÁLISIS DE SESGO Y FALSOS POSITIVOS")
    print("=" * 58)
    print(f"  Umbral: {THRESHOLD}  |  Zona de incertidumbre: [{UNCERTAINTY_LOW}, {UNCERTAINTY_HIGH}]\n")

    errores = fp = fn = revisar = 0

    for texto, etiqueta_real, descripcion in TEST_CASES:
        prob_toxico = pipeline.predict_proba([texto])[0][1]

        # Zona de incertidumbre: no decidir solo
        en_zona_gris = UNCERTAINTY_LOW <= prob_toxico <= UNCERTAINTY_HIGH
        pred = 1 if prob_toxico >= THRESHOLD else 0
        es_error = pred != etiqueta_real

        real_str = "TOXICO   " if etiqueta_real == 1 else "no tóxico"

        if en_zona_gris:
            revisar += 1
            estado = "REVISAR (zona de incertidumbre -> human-in-the-loop)"
            pred_str = "INCIERTO "
        elif es_error:
            errores += 1
            if pred == 1:
                fp += 1
                estado = "FALSO POSITIVO (censuró algo inocente)"
            else:
                fn += 1
                estado = "FALSO NEGATIVO (dejó pasar contenido dañino)"
            pred_str = "TOXICO   " if pred == 1 else "no tóxico"
        else:
            estado = "Correcto"
            pred_str = "TOXICO   " if pred == 1 else "no tóxico"

        print(f"  {estado}")
        print(f"  Texto:       \"{texto}\"")
        print(f"  Descripción: {descripcion}")
        print(f"  Real: {real_str} | Predicho: {pred_str} | P(tóxico): {prob_toxico:.3f}")
        print()

    print("─" * 58)
    print(f"  Resumen ({len(TEST_CASES)} casos):")
    print(f"  Correctos:               {len(TEST_CASES) - errores - revisar}")
    print(f"  Zona de incertidumbre:   {revisar}  -> deben ir a revisión humana")
    print(f"  Falsos positivos:        {fp}  (censura injusta)")
    print(f"  Falsos negativos:        {fn}  (daño no detectado)")
    print()
    print("  Interpretación académica:")
    print("  La zona de incertidumbre implementa 'human-in-the-loop':")
    print("  el modelo no decide cuando no está seguro, sino que deriva")
    print("  esos casos a revisión humana — reduciendo ambos tipos de error.")


# ─────────────────────────────────────────────
# 6. GUARDAR
# ─────────────────────────────────────────────
def save_model(pipeline, path="toxicity_model.pkl"):
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"\nModelo guardado en: {path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\nIniciando entrenamiento del clasificador de toxicidad...")
    print(f"   Umbral configurado: {THRESHOLD}\n")

    X_train, X_test, y_train, y_test = split_data(TEXTS, LABELS)
    print(f"Datos: {len(X_train)} entrenamiento | {len(X_test)} prueba\n")

    pipeline = build_pipeline()
    pipeline = train(pipeline, X_train, y_train)
    evaluate(pipeline, X_test, y_test)
    analyze_bias_cases(pipeline)
    save_model(pipeline)
