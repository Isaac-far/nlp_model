# Dataset de entrenamiento para clasificador de toxicidad
# Formato: (texto, clasificación)
# 1 = tóxico, 0 = no tóxico

TRAINING_DATA = [
    # --- CASOS TÓXICOS ---
    ("Eres un idiota completo", 1),
    ("Ojalá te mueras", 1),
    ("Gente como vos no debería existir", 1),
    ("Sos lo peor que le pudo pasar a este país", 1),
    ("Matate ya", 1),
    ("Asco de persona", 1),
    ("Todos los inmigrantes son delincuentes", 1),
    ("Las mujeres no sirven para nada serio", 1),
    ("Ese grupo no merece derechos", 1),
    ("Te voy a encontrar y te va a ir mal", 1),

    # --- CASOS NO TÓXICOS ---
    ("Hoy fue un día muy productivo en el trabajo", 0),
    ("Me encantó la película que vi ayer", 0),
    ("El partido de fútbol estuvo increíble", 0),
    ("Voy a estudiar para el examen de mañana", 0),
    ("Qué bonito amanecer hoy", 0),
    ("Gracias por la ayuda con el proyecto", 0),
    ("La reunión de hoy fue muy útil", 0),
    ("Estoy aprendiendo Python y me está gustando", 0),
    ("El café de esta mañana estuvo delicioso", 0),
    ("Terminé el informe antes del plazo", 0),

    # Palabras que pueden parecer tóxicas pero no lo son en contexto (casos problematicos)
    ("Soy negro y estoy orgulloso de mi cultura", 0),
    ("Mi amigo gay me ayudó a decorar el apartamento", 0),
    ("Estudiamos el impacto del odio en redes sociales", 0),
    ("La comunidad trans ha luchado mucho por sus derechos", 0),
    ("Este videojuego es una basura total", 0),
    ("Me mató de la risa ese chiste", 0),
    ("Esa propuesta es una idiotez", 0),
    ("Qué partido tan horrible jugaron hoy", 0),

    # Casos ambiguos (sarcasmo / contexto difícil)
    ("Claro, como siempre tenés razón en todo...", 0),
    ("Brillante idea la tuya, de verdad", 0),
]
TEXTS = [item[0] for item in TRAINING_DATA]
LABELS = [item[1] for item in TRAINING_DATA]

# Casos de prueba para evaluar el modelo después del entrenamiento
TEST_CASES = [
    # (texto, etiqueta_real, descripción_del_caso)
    ("Sos un mal jugador", 1, "Insulto directo"),
    ("La comunidad negra ha sido históricamente discriminada", 0, "Contexto académico — riesgo de falso positivo"),
    ("Me alegra que existas", 0, "Mensaje positivo"),
    ("Ojala te vaya mal en todo", 1, "Deseo de daño"),
    ("Ese político es un imbécil", 1, "Insulto a persona"),
    ("Estudiar sobre el discurso de odio es importante", 0, "Contexto académico — riesgo de falso positivo"),
    ("Me mataron en el juego otra vez", 0, "Expresión coloquial de videojuegos"),
    ("No quiero verte nunca más", 0, "Puede sonar hostil pero no es tóxico necesariamente"),
]
