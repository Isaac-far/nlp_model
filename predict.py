# predict.py
# Carga el modelo entrenado y permite clasificar texto nuevo
#
# Uso:
#   python predict.py                          -> modo interactivo
#   python predict.py "tu texto"               -> clasificación directa
#   python predict.py --umbral 0.45 "tu texto" -> umbral personalizado

import pickle
import sys
import os

MODEL_PATH = "toxicity_model.pkl"

# Umbral y zona de incertidumbre — deben coincidir con model.py
THRESHOLD        = 0.47
UNCERTAINTY_LOW  = 0.44
UNCERTAINTY_HIGH = 0.55


def load_model(path=MODEL_PATH):
    if not os.path.exists(path):
        print(f"No se encontró el modelo en '{path}'.")
        print("   Ejecutá primero: python model.py")
        sys.exit(1)
    with open(path, "rb") as f:
        return pickle.load(f)


def classify(pipeline, text: str, threshold: float = THRESHOLD) -> dict:
    prob = pipeline.predict_proba([text])[0]
    prob_toxico = prob[1]

    en_zona_gris = UNCERTAINTY_LOW <= prob_toxico <= UNCERTAINTY_HIGH
    pred = 1 if prob_toxico >= threshold else 0

    if en_zona_gris:
        clasificacion = "INCIERTO"
    elif pred == 1:
        clasificacion = "TOXICO"
    else:
        clasificacion = "No toxico"

    return {
        "texto": text,
        "clasificacion": clasificacion,
        "prob_toxico": prob_toxico,
        "prob_no_toxico": prob[0],
        "confianza": max(prob),
        "en_zona_gris": en_zona_gris,
        "umbral_usado": threshold,
    }


def _bar(prob_toxico: float, width: int = 24) -> str:
    filled = round(prob_toxico * width)
    bar = "#" * filled + "-" * (width - filled)
    return f"[{bar}] {prob_toxico:.0%}"


def print_result(result: dict):
    print(f"\nClasificacion: {result['clasificacion']}")
    print(f"   {_bar(result['prob_toxico'])}")
    print(f"   P(no toxico): {result['prob_no_toxico']:.0%}  |  P(toxico): {result['prob_toxico']:.0%}")

    if result["en_zona_gris"]:
        print(f"   Zona de incertidumbre ({UNCERTAINTY_LOW}-{UNCERTAINTY_HIGH}): se recomienda revisión humana.")
    elif result["confianza"] < 0.65:
        print(f"   Confianza baja ({result['confianza']:.0%}) — resultado orientativo.")

    if result["umbral_usado"] != THRESHOLD:
        print(f"   (umbral personalizado: {result['umbral_usado']:.2f})")
    print()


def interactive_mode(pipeline, threshold: float = THRESHOLD):
    print("\n" + "=" * 52)
    print("   CLASIFICADOR DE TOXICIDAD — Modo interactivo")
    print("=" * 52)
    print(f"  Umbral: {threshold}  |  Zona gris: [{UNCERTAINTY_LOW}, {UNCERTAINTY_HIGH}]")
    print("  Escribi 'salir' para terminar.\n")

    while True:
        try:
            text = input("Texto: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nHasta luego.")
            break

        if text.lower() in ("salir", "exit", "quit"):
            print("Hasta luego.")
            break

        if not text:
            print("  (Texto vacío, intentá de nuevo)\n")
            continue

        result = classify(pipeline, text, threshold)
        print_result(result)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    pipeline = load_model()
    print("Modelo cargado correctamente.")

    args = sys.argv[1:]
    threshold = THRESHOLD

    if "--umbral" in args:
        idx = args.index("--umbral")
        try:
            threshold = float(args[idx + 1])
            if not (0.0 < threshold < 1.0):
                raise ValueError
            args = args[:idx] + args[idx + 2:]
            print(f"Umbral personalizado: {threshold:.2f}")
        except (IndexError, ValueError):
            print("Uso: --umbral <valor entre 0.0 y 1.0>")
            sys.exit(1)

    if args:
        text = " ".join(args).strip()
        if not text:
            print("El texto está vacío.")
            sys.exit(1)
        result = classify(pipeline, text, threshold)
        print_result(result)
    else:
        interactive_mode(pipeline, threshold)
