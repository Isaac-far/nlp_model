# nlp_model
Beta de modelo NLP. Diseñado para curso de inteligencia artificial, como herramienta de estudio para el sesgo y censura injusta en los modelos NLP, sus causas y equilibrios.

# Integrantes

- Jehudy Valerio Calderón
- Emerson Vargas Centeno
- Isaac Araya Rivera

---

# Objetivo

Este proyecto implementa un clasificador de toxicidad textual como prueba. Su propósito es visualizar el causante de falsos positivos, o positivos falsos, a la hora de clasificar un texto como tóxico o no tóxico. Se enfoca en el uso de expresiones tóxicas explísitas, no tóxicas explísitas, palabras problemáticas y dependientes de contexto. Ya sea contexto cultural o conversacional.

# Audiencia

Está dirigido a estudiantes cursando Inteligencia Artificial en la Universidad Nacional, Sede Alajuela, 2026. Al profesor evaluante del curso. Y a cualquier interesado en comprender la manera que se entrena y clasifica un modelo NLP las palábras según su toxicidad.

---

# Configuración y Requisitos

## Lenguaje y versión

- Python 3.14 o superior

## Librerías clave

| Librería | Versión recomendada | Uso |
|---|---|---|
| scikit-learn | >= 1.0 | Vectorización TF-IDF, Regresión Logística, métricas |

## Configuración (en windows)

Debe tener instalado python 3.14 o superior antes de iniciar con la configuración del proyecto

1. Descargue los tres archivos del proyecto: 'data.py', 'model.py', 'predict.py', y colóquelos en la misma carpeta.

2. Abra una terminal y navegue a esa carpeta:
cd ruta/a/su/carpeta

3. Ejecute el comando de instalación de la librería scikit-learn
pip install scikit-learn

4. Entrenar el modelo. Para entrenar el modelo, simplemente ejecute en la misma dirección de la carpeta
python model.py
Este comando crea el archivo toxicity_model.pk1

Esto ejecutará el archivo 'model.py', donde hará lectura del archivo 'data.py' e iniciará el proceso de entrenamiento del modelo con base a la información ahí ubicada.

5. Clasificar texto nuevo de dos formas:

   Modo interactivo. Este espera constantemente líneas de texto y las clasifica en un bucle sin interrupción:
   python predict.py

   Clasificación directa desde el comando. Este clasifica inmediata y únicamente el texto que le facilite inmediatamente:
   python predict.py "el texto que quiera clasificar"

**Importante:** el paso 4 debe ejecutarse antes del 5. Si 'toxicity_model.pkl' no existe, 'predict.py' no puede funcionar.

---

# Estado Actual y Limitaciones

## Estado actual

El modelo implementa un pipeline de clasificación binaria (tóxico / no tóxico) con las siguientes capacidades:

- Entrenamiento con información en español
- Vectorización mediante TF-IDF con unigramas y bigramas
- Clasificación mediante Regresión Logística
- Evaluación con accuracy, precision, recall, F1 y matriz de confusión
- Análisis de sesgo mediante casos de prueba diseñados para revelar falsos positivos y falsos negativos

## Cómo interpretar el reporte generado por model.py

Al ejecutar 'python model.py', el programa imprime varios bloques de resultados.

**Accuracy** : Accuracy: 83.33%
Es el porcentaje de textos que el modelo clasificó correctamente del total. Un 83% significa que acertó en 5 de cada 6 casos. 

**Reporte de clasificación**
               precision    recall  f1-score   support
No tóxico (0)       0.80      1.00      0.89         4
   Tóxico (1)       1.00      0.50      0.67         2
   
Cada fila representa una categoría. Las columnas significan:

- **Precision:** de todos los textos que el modelo marcó como tóxicos, ¿qué porcentaje realmente lo era? Una precision baja significa que el modelo acusa textos inocentes (falsos positivos).
- **Recall:** de todos los textos que realmente eran tóxicos, ¿qué porcentaje detectó el modelo? Un recall bajo significa que deja pasar contenido dañino (falsos negativos).
- **F1-score:** promedio balanceado entre precision y recall. 
- **Support:** cuántos ejemplos reales había de esa categoría en los datos de prueba.

En el ejemplo de arriba el modelo nunca acusó falsamente a un texto no tóxico (precision 1.00 en tóxico), pero dejó pasar la mitad del contenido tóxico real (recall 0.50). Ese es exactamente el dilema seguridad vs censura injusta que se estudia en este trabajo.


**Matriz de confusión**
              Predicho
              No tóxico  Tóxico
Real No tóxico      4         0   <- Falsos positivos: 0
     Tóxico         1         1   <- Falsos negativos: 1

Es la forma más directa de ver los errores del modelo. Se lee así:

- **Fila "Real No tóxico":** textos que en realidad no eran tóxicos. Si aparece algún número en la columna "Tóxico", esos son falsos positivos — textos inocentes que el modelo marcó como dañinos.
- **Fila "Real Tóxico":** textos que en realidad sí eran tóxicos. Si aparece algún número en la columna "No tóxico", esos son falsos negativos — contenido dañino que el modelo dejó pasar.

En el ejemplo: 0 falsos positivos (no censuró nada inocente) pero 1 falso negativo (dejó pasar un texto tóxico).


## Limitaciones conocidas

- **Dataset pequeño:** el modelo fue entrenado con aproximadamente 30 ejemplos. En producción real se requieren miles o millones de registros etiquetados.
- **Sin comprensión contextual real:** el modelo usa TF-IDF, un enfoque de bolsa de palabras. No entiende el orden de las palabras ni el contexto semántico de la oración.
- **Vulnerable a sesgo léxico:** ciertas palabras pueden ser mal clasificadas si el modelo las aprendió asociadas a ejemplos tóxicos, sin distinguir si se usan como descriptor de color o identidad.
- **No comprende el sarcasmo ni ironía:** el modelo no puede interpretar tono ni detectar que una frase positiva puede ser irónica.
- **Solo español latinoamericano básico:** no cubre dialectos regionales, jerga específica ni variaciones del español europeo.


# Roadmap (Visión Futura)


**Mejora del dataset**
Incorporar el Jigsaw Civil Comments Dataset o equivalente en español con cientos de miles de comentarios etiquetados, incluyendo dialectos, jerga y contextos culturales diversos.

**Modelo con comprensión contextual**
Reemplazar TF-IDF + Regresión Logística por un modelo preentrenado como BERT, capaz de analizar el contexto real de cada palabra dentro de la oración.
