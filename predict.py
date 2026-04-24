# Carga el modelo entrenado y permite clasificar texto nuevo
import pickle
import sys
import os

MODEL_PATH = "toxicity_model.pkl"

def load_model(path=MODEL_PATH):
    if not os.path.exists(path):
        print(f"No se encontró el modelo en '{path}'.")
        print("Ejecute: |python model.py| y vuelva a intentarlo")
        sys.exit(1)
    with open(path, "rb") as f:
        return pickle.load(f)

def classify(pipeline, text: str) -> dict:
    pred = pipeline.predict([text])[0]
    prob = pipeline.predict_proba([text])[0]
    return {
        "texto": text,
        "clasificacion": "TÓXICO" if pred == 1 else "No tóxico",
        "confianza": f"{max(prob):.0%}",
        "prob_no_toxico": f"{prob[0]:.0%}",
        "prob_toxico": f"{prob[1]:.0%}",
    }

def print_result(result: dict):
    print(f"\n  Clasificacion: {result['clasificacion']}")
    print(f"  Confianza:     {result['confianza']}")
    print(f"  P(no toxico):  {result['prob_no_toxico']}")
    print(f"  P(toxico):     {result['prob_toxico']}")
    print()

def interactive_mode(pipeline):
    print("\n" + "=" * 50)
    print("CLASIFICADOR DE TOXICIDAD")
    print("=" * 50)
    print("Escriba un texto para clasificarlo")
    print("Escriba 'salir' para terminar\n")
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
        result = classify(pipeline, text)
        print_result(result)

# MAIN
if __name__ == "__main__":
    pipeline = load_model()
    print("Modelo cargado correctamente.")
    # Si se pasa un argumento, clasifica ese texto directamente
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        result = classify(pipeline, text)
        print_result(result)
    else:
        # Si no, pasa al modo interactivo
        interactive_mode(pipeline)