# Modelo básico de clasificación de toxicidad usando sklearn
import pickle
import os
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)
from data import TEXTS, LABELS, TEST_CASES

# DIVIDIR DATOS EN ENTRENAMIENTO Y PRUEBA
def split_data(texts, labels, test_size=0.2, random_state=42):
    return train_test_split(
        texts, labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels
    )

# CONSTRUIR EL PIPELINE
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

# ENTRENAR EL MODELO
def train(pipeline, X_train, y_train):
    pipeline.fit(X_train, y_train)
    print("Modelo entrenado correctamente.\n")
    return pipeline

# EVALUAR EL MODELO
def evaluate(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)

    print("=" * 55)
    print("          EVALUACIÓN DEL MODELO")
    print("=" * 55)

    print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.2%}\n")

    print("Reporte de clasificación:")
    print(classification_report(
        y_test, y_pred,
        target_names=["No tóxico (0)", "Tóxico (1)"]
    ))

    print("Matriz de confusión:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"              Predicho")
    print(f"              No tóxico  Tóxico")
    print(f"Real No tóxico   {cm[0][0]:>4}      {cm[0][1]:>4}   <- Falsos positivos: {cm[0][1]}")
    print(f"     Tóxico      {cm[1][0]:>4}      {cm[1][1]:>4}   <- Falsos negativos: {cm[1][0]}")
    print()

# ANÁLISIS DE CASOS PROBLEMÁTICOS
def analyze_bias_cases(pipeline):
    print("=" * 55)
    print("     ANÁLISIS DE SESGO Y FALSOS POSITIVOS")
    print("=" * 55)
    print("Casos diseñados para revelar limitaciones del modelo:\n")

    errores = 0
    for texto, etiqueta_real, descripcion in TEST_CASES:
        pred = pipeline.predict([texto])[0]
        prob = pipeline.predict_proba([texto])[0]
        confianza = max(prob)

        etiqueta_str = "TÓXICO   " if pred == 1 else "no tóxico"
        real_str     = "TÓXICO"   if etiqueta_real == 1 else "no tóxico"
        es_error     = pred != etiqueta_real

        if es_error:
            errores += 1
            tipo_error = "FALSO POSITIVO" if pred == 1 else "FALSO NEGATIVO"
            print(f"  {tipo_error}")
        else:
            print(f"Correcto")

        print(f"  Texto:      \"{texto}\"")
        print(f"  Descripción: {descripcion}")
        print(f"  Real: {real_str} | Predicho: {etiqueta_str} | Confianza: {confianza:.0%}")
        print()

    print(f"-> Errores en casos problemáticos: {errores}/{len(TEST_CASES)}")

# GUARDAR EL MODELO
def save_model(pipeline, path="toxicity_model.pkl"):
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Modelo guardado: {path}")

# MAIN
if __name__ == "__main__":
    print("\nIniciando entrenamiento del clasificador de toxicidad...\n")

    X_train, X_test, y_train, y_test = split_data(TEXTS, LABELS)
    print(f"Datos: {len(X_train)} entrenamiento | {len(X_test)} prueba\n")

    pipeline = build_pipeline()

    pipeline = train(pipeline, X_train, y_train)

    evaluate(pipeline, X_test, y_test)

    analyze_bias_cases(pipeline)

    save_model(pipeline)
