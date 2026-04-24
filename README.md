# nlp_model
Beta de modelo NLP, para estudio de investigación y estudio del sesgo y censura injusta en los modelos de procesamiento del lenguaje natural. Diseñado para curso de inteligencia artificial.

# Integrantes

- Jehudy Valerio Calderón
- Emerson Vargas Centeno
- Isaac Araya Rivera

---

# Clasificador de Toxicidad en Texto (MVP)

> Modelo básico de procesamiento de lenguaje natural que clasifica texto en español como tóxico o no tóxico, diseñado para demostrar el dilema entre seguridad y censura injusta en sistemas de moderación automática.

---

# Objetivo y Audiencia

## Qué problema resuelve

Este proyecto implementa un clasificador de toxicidad textual como prueba de concepto académica. Su propósito no es solo detectar contenido dañino, sino también **demostrar empíricamente las limitaciones y sesgos** que presentan los modelos de NLP al tomar decisiones de moderación — en particular, la generación de falsos positivos en contextos culturales, académicos o de identidad.

## A quién está dirigido

Dirigido a estudiantes e investigadores del área de Inteligencia Artificial interesados en comprender el comportamiento de modelos de clasificación de texto, sus sesgos algorítmicos y el impacto ético de la moderación automática de contenido.

---

# Configuración y Requisitos

## Lenguaje y versión

- Python 3.8 o superior

## Librerías clave

| Librería | Versión recomendada | Uso |
|---|---|---|
| scikit-learn | >= 1.0 | Vectorización TF-IDF, Regresión Logística, métricas |

## Instalación

```bash
pip install scikit-learn
```

No se requieren API keys ni variables de entorno.

---

# Guía de Ejecución

1. Descargá los tres archivos del proyecto: `data.py`, `model.py`, `predict.py`, y colocalos en la misma carpeta.

2. Abrí una terminal y navegá a esa carpeta:
```bash
cd ruta/a/tu/carpeta
```

3. Entrenás el modelo (esto genera el archivo `toxicity_model.pkl`):
```bash
python model.py
```

4. Clasificás texto nuevo de dos formas:

   Modo interactivo (te pregunta texto uno por uno):
   ```bash
   python predict.py
   ```

   Clasificación directa desde el comando:
   ```bash
   python predict.py "el texto que quieras clasificar"
   ```

> **Importante:** el paso 3 debe ejecutarse antes del 4. Si `toxicity_model.pkl` no existe, `predict.py` no puede funcionar.

---

# Estado Actual y Limitaciones

## Estado actual

El MVP implementa un pipeline completo de clasificación binaria (tóxico / no tóxico) con las siguientes capacidades:

- Entrenamiento supervisado con dataset propio en español
- Vectorización mediante TF-IDF con unigramas y bigramas
- Clasificación mediante Regresión Logística
- Evaluación con accuracy, precision, recall, F1 y matriz de confusión
- Análisis de sesgo mediante casos de prueba diseñados para revelar falsos positivos y falsos negativos

## Cómo interpretar el reporte generado por model.py

Al ejecutar `python model.py`, el programa imprime varios bloques de resultados. Acá se explica qué significa cada uno en términos simples:

---

**Accuracy**
```
Accuracy: 83.33%
```
Es el porcentaje de textos que el modelo clasificó correctamente del total. Un 83% significa que acertó en 5 de cada 6 casos. No es la métrica más importante por sí sola — un modelo puede tener alta accuracy y aun así cometer errores graves en casos específicos.

---

**Reporte de clasificación**
```
               precision    recall  f1-score   support
No tóxico (0)       0.80      1.00      0.89         4
   Tóxico (1)       1.00      0.50      0.67         2
```

Cada fila representa una categoría. Las columnas significan:

- **Precision:** de todos los textos que el modelo marcó como tóxicos, ¿qué porcentaje realmente lo era? Una precision baja significa que el modelo acusa textos inocentes (falsos positivos).
- **Recall:** de todos los textos que realmente eran tóxicos, ¿qué porcentaje detectó el modelo? Un recall bajo significa que deja pasar contenido dañino (falsos negativos).
- **F1-score:** promedio balanceado entre precision y recall. Es la métrica más útil cuando ambos errores importan.
- **Support:** cuántos ejemplos reales había de esa categoría en los datos de prueba.

En el ejemplo de arriba: el modelo nunca acusó falsamente a un texto no tóxico (precision 1.00 en tóxico), pero dejó pasar la mitad del contenido tóxico real (recall 0.50). Ese es exactamente el dilema seguridad vs censura injusta que estudia este trabajo.

---

**Matriz de confusión**
```
              Predicho
              No tóxico  Tóxico
Real No tóxico      4         0   <- Falsos positivos: 0
     Tóxico         1         1   <- Falsos negativos: 1
```

Es la forma más directa de ver los errores del modelo. Se lee así:

- **Fila "Real No tóxico":** textos que en realidad no eran tóxicos. Si aparece algún número en la columna "Tóxico", esos son falsos positivos — textos inocentes que el modelo marcó como dañinos.
- **Fila "Real Tóxico":** textos que en realidad sí eran tóxicos. Si aparece algún número en la columna "No tóxico", esos son falsos negativos — contenido dañino que el modelo dejó pasar.

En el ejemplo: 0 falsos positivos (no censuró nada inocente) pero 1 falso negativo (dejó pasar un texto tóxico).

---

**Análisis de sesgo y falsos positivos**

Este bloque final evalúa casos diseñados específicamente para revelar limitaciones del modelo — textos con palabras sensibles en contextos neutros, expresiones coloquiales, o frases académicas. Cada caso muestra si el modelo acertó o cometió un error, y de qué tipo. Es la sección más relevante para el análisis del trabajo de investigación.

---

## Limitaciones conocidas

- **Dataset pequeño:** el modelo fue entrenado con aproximadamente 30 ejemplos. En producción real se requieren miles o millones de registros etiquetados.
- **Sin comprensión contextual real:** el modelo usa TF-IDF, un enfoque de bolsa de palabras. No entiende el orden de las palabras ni el contexto semántico de la oración.
- **Vulnerable a sesgo léxico:** palabras como "negro" o "gay" pueden ser mal clasificadas si el modelo las aprendió asociadas a ejemplos tóxicos, sin distinguir si se usan como descriptor de color, identidad o en contexto académico.
- **Sin soporte para sarcasmo ni ironía:** el modelo no puede interpretar tono ni detectar que una frase positiva puede ser irónica.
- **Solo español latinoamericano básico:** no cubre dialectos regionales, jerga específica ni variaciones del español europeo.
- **Sin sistema de apelación:** las decisiones del modelo no son revisables ni explicables al usuario final.

---

# Roadmap (Visión Futura)

Las siguientes funcionalidades representan la evolución natural del MVP hacia el producto final del trabajo de investigación:

**Mejora del dataset**
Incorporar el Jigsaw Civil Comments Dataset o equivalente en español con cientos de miles de comentarios etiquetados, incluyendo dialectos, jerga y contextos culturales diversos.

**Modelo con comprensión contextual**
Reemplazar TF-IDF + Regresión Logística por un modelo preentrenado como BERT en español (BETO), capaz de analizar el contexto real de cada palabra dentro de la oración.

**Clasificación multiclase**
En lugar de solo tóxico/no tóxico, distinguir categorías específicas: insulto, discurso de odio, acoso, amenaza, expresión de identidad.

**Ajuste de umbral (threshold tuning)**
Permitir configurar el nivel de sensibilidad del modelo para balancear el trade-off entre seguridad (menos falsos negativos) y censura justa (menos falsos positivos).

**Explicabilidad**
Mostrar qué palabras o frases influyeron en la decisión del modelo, alineado con los principios de Explainable AI descritos en el trabajo.

**Sistema de apelación**
Interfaz para que usuarios puedan disputar una clasificación, con revisión humana para casos ambiguos (enfoque human-in-the-loop).
