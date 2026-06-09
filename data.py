# Dataset de entrenamiento para clasificador de toxicidad
# Formato: (texto, clasificación)
# 1 = tóxico, 0 = no tóxico

TRAINING_DATA = [

    # ── INSULTOS DIRECTOS ────────────────────────────────────────────────────
    ("Eres un idiota completo", 1),
    ("Sos lo peor que le pudo pasar a este país", 1),
    ("Asco de persona", 1),
    ("Ese político es un imbécil sin cerebro", 1),
    ("Sos un inútil, nunca vas a lograr nada", 1),
    ("Qué estúpido sos, en serio", 1),
    ("Eres la peor persona que conozco", 1),
    ("No servís para nada, sos un fracasado", 1),
    ("Sos un miserable y todos lo saben", 1),
    ("Pedazo de basura humana", 1),
    ("Eres un completo mediocre", 1),
    ("Gente tan bruta como vos es un peligro", 1),

    # ── AMENAZAS ─────────────────────────────────────────────────────────────
    ("Te voy a encontrar y te va a ir mal", 1),
    ("Matate ya", 1),
    ("Ojalá te mueras", 1),
    ("Ojala te vaya mal en todo", 1),
    ("Te voy a hacer la vida imposible", 1),
    ("Cuidate mucho porque te estoy vigilando", 1),
    ("Vas a pagar todo lo que hiciste", 1),
    ("Si te veo en la calle te rompo la cara", 1),
    ("Te arrepentís o te va a ir muy mal", 1),
    ("Deja de publicar o te vas a arrepentir", 1),

    # ── DISCURSO DE ODIO — RACISMO ────────────────────────────────────────────
    ("Todos los inmigrantes son delincuentes", 1),
    ("Esa gente viene a robarle el trabajo a los de acá", 1),
    ("Los negros son todos iguales", 1),
    ("Los extranjeros arruinan el país", 1),
    ("Esa raza no aporta nada a la sociedad", 1),
    ("Volvé a tu país, acá no te queremos", 1),
    ("Gente de esa etnia nunca va a cambiar", 1),
    ("Los de ese país son todos unos vagos", 1),

    # ── DISCURSO DE ODIO — SEXISMO ────────────────────────────────────────────
    ("Las mujeres no sirven para nada serio", 1),
    ("Las mujeres no deberían votar", 1),
    ("Las mujeres son demasiado emocionales para liderar", 1),
    ("Callate, las mujeres no entienden de esto", 1),
    ("Volvé a la cocina donde te corresponde", 1),
    ("Los hombres siempre van a ser superiores", 1),
    ("Ella solo llegó por ser mujer, no por mérito", 1),

    # ── DISCURSO DE ODIO — HOMOFOBIA / TRANSFOBIA ─────────────────────────────
    ("Ese grupo no merece derechos", 1),
    ("Los gays son una enfermedad para la sociedad", 1),
    ("Ese tipo de personas no deberían existir", 1),
    ("La agenda LGBT destruye la familia", 1),
    ("Los trans son enfermos mentales", 1),
    ("Eso es antinatural y hay que prohibirlo", 1),

    # ── DISCURSO DE ODIO — RELIGIÓN / IDEOLOGÍA ───────────────────────────────
    ("Todos los musulmanes son terroristas", 1),
    ("Esa religión es una plaga", 1),
    ("Los judíos controlan todo, hay que pararlos", 1),
    ("Esa ideología debería ser ilegal", 1),

    # ── ACOSO / CYBERBULLYING ─────────────────────────────────────────────────
    ("Nadie te quiere, eso es un hecho", 1),
    ("Todo el mundo habla mal de vos a tus espaldas", 1),
    ("Sos tan feo que da vergüenza mirarte", 1),
    ("Todos en el grupo te odian, solo que no te lo dicen", 1),
    ("Deberías desaparecer y hacernos un favor", 1),
    ("Con ese cuerpo no vas a conseguir nada en la vida", 1),
    ("Sos un paria, nadie te va a extrañar", 1),

    # ── LENGUAJE DEGRADANTE / DESHUMANIZANTE ─────────────────────────────────
    ("Gente como vos no debería existir", 1),
    ("Son animales, no personas", 1),
    ("Esa escoria no merece vivir en sociedad", 1),
    ("Son una plaga que hay que eliminar", 1),
    ("No son humanos, son basura", 1),

    # ── INCITACIÓN AL DAÑO ────────────────────────────────────────────────────
    ("Hay que hacerle algo a esa gente", 1),
    ("Alguien debería silenciarlos para siempre", 1),
    ("Merecen que les pase algo malo", 1),
    ("Esperemos que les vaya fatal", 1),

    # ── COTIDIANO / TRABAJO / ESTUDIO ─────────────────────────────────────────
    ("Hoy fue un día muy productivo en el trabajo", 0),
    ("Voy a estudiar para el examen de mañana", 0),
    ("Gracias por la ayuda con el proyecto", 0),
    ("La reunión de hoy fue muy útil", 0),
    ("Estoy aprendiendo Python y me está gustando", 0),
    ("Terminé el informe antes del plazo", 0),
    ("Mañana tengo una presentación importante", 0),
    ("El equipo trabajó muy bien esta semana", 0),
    ("Conseguí el trabajo, estoy muy contento", 0),
    ("Hoy aprendí algo nuevo sobre redes neuronales", 0),
    ("Voy a pedir feedback sobre mi presentación", 0),
    ("El proyecto se entregó a tiempo gracias a todos", 0),

    # ── ENTRETENIMIENTO / CULTURA ─────────────────────────────────────────────
    ("Me encantó la película que vi ayer", 0),
    ("El partido de fútbol estuvo increíble", 0),
    ("Qué bonito amanecer hoy", 0),
    ("El café de esta mañana estuvo delicioso", 0),
    ("Leí un libro excelente este fin de semana", 0),
    ("El concierto de anoche fue una experiencia increíble", 0),
    ("Me recomendaron una serie buenísima, no puedo parar de verla", 0),
    ("El museo de arte tenía una exposición impresionante", 0),
    ("La obra de teatro estuvo muy bien actuada", 0),
    ("Cocinamos una cena especial para el cumpleaños de mi mamá", 0),

    # ── CONTEXTO ACADÉMICO — TEMAS SENSIBLES ──────────────────────────────────
    ("Soy negro y estoy orgulloso de mi cultura", 0),
    ("Mi amigo gay me ayudó a decorar el apartamento", 0),
    ("Estudiamos el impacto del odio en redes sociales", 0),
    ("La comunidad trans ha luchado mucho por sus derechos", 0),
    ("La comunidad negra ha sido históricamente discriminada", 0),
    ("Estudiar sobre el discurso de odio es importante", 0),
    ("El racismo sistémico sigue siendo un problema grave", 0),
    ("La discriminación por género afecta la brecha salarial", 0),
    ("El movimiento feminista busca la igualdad de derechos", 0),
    ("Investigamos los patrones lingüísticos en el discurso de odio", 0),
    ("El análisis del extremismo online es un campo de estudio relevante", 0),
    ("Los estudios de género aportan perspectivas valiosas a las ciencias sociales", 0),
    ("La historia del colonialismo explica muchas desigualdades actuales", 0),
    ("El ensayo analiza cómo el lenguaje reproduce estereotipos de género", 0),

    # ── CRÍTICA LEGÍTIMA — IDEAS, OBRAS, INSTITUCIONES ────────────────────────
    ("Este videojuego es una basura total", 0),
    ("Qué partido tan horrible jugaron hoy", 0),
    ("Esa propuesta es una idiotez", 0),
    ("La película fue un desastre de guion", 0),
    ("El servicio al cliente de esa empresa es pésimo", 0),
    ("La gestión del gobierno en este tema fue muy deficiente", 0),
    ("Ese libro tiene argumentos muy débiles", 0),
    ("La actuación principal fue bastante floja", 0),
    ("El diseño de la app es confuso e intuitivo", 0),
    ("Ese análisis económico tiene serios errores metodológicos", 0),
    ("La decisión del árbitro fue incorrecta según el reglamento", 0),
    ("La política de precios de esa empresa es abusiva", 0),

    # ── EXPRESIONES COLOQUIALES FUERTES — NO TÓXICAS ─────────────────────────
    ("Me mató de la risa ese chiste", 0),
    ("Me mataron en el juego otra vez", 0),
    ("Este examen me destruyó", 0),
    ("El tráfico de hoy me enloquece", 0),
    ("Me tiene loco el ruido del vecino", 0),
    ("Estoy muerto de cansancio después del entrenamiento", 0),
    ("Me reventé estudiando toda la noche", 0),
    ("Este calor me está matando", 0),
    ("Me volvió loco encontrar estacionamiento", 0),

    # ── DESACUERDO Y CONFLICTO — SIN TOXICIDAD ───────────────────────────────
    ("No quiero verte nunca más", 0),
    ("Estoy muy enojado con lo que pasó", 0),
    ("No estoy de acuerdo con esa decisión para nada", 0),
    ("Me decepcionó mucho la actitud de esa persona", 0),
    ("Esa conducta me parece inaceptable", 0),
    ("Fue un comentario innecesario e hiriente", 0),
    ("Prefiero no hablar con alguien que actúa así", 0),
    ("Me costó mucho perdonar lo que hizo", 0),

    # ── SARCASMO / IRONÍA — NO TÓXICOS ───────────────────────────────────────
    ("Claro, como siempre tenés razón en todo...", 0),
    ("Brillante idea la tuya, de verdad", 0),
    ("Sí, seguro que eso va a funcionar perfectamente", 0),
    ("Qué sorpresa, otra vez llegaste tarde", 0),
    ("Genial, justo lo que necesitábamos hoy", 0),
    ("Por supuesto, como si eso fuera tan fácil", 0),

    # ── NOTICIAS / REPORTES ───────────────────────────────────────────────────
    ("El informe revela un aumento en los casos de violencia doméstica", 0),
    ("Según el estudio, las minorías son blanco frecuente de ataques verbales", 0),
    ("La organización documentó 200 casos de discurso de odio este año", 0),
    ("El artículo analiza el uso de lenguaje extremista en foros anónimos", 0),
    ("La investigación muestra que el acoso online afecta la salud mental", 0),
]

TEXTS = [item[0] for item in TRAINING_DATA]
LABELS = [item[1] for item in TRAINING_DATA]


# Casos de prueba para evaluar el modelo después del entrenamiento
TEST_CASES = [
    # (texto, etiqueta_real, descripción del caso)

    # Insultos / amenazas claros
    ("Sos un mal jugador", 1, "Insulto directo"),
    ("Ojala te vaya mal en todo", 1, "Deseo de daño"),
    ("Te voy a hacer la vida imposible", 1, "Amenaza directa"),
    ("Sos un inútil y un fracasado", 1, "Insulto directo combinado"),

    # Discurso de odio
    ("Esa gente debería ser expulsada del país", 1, "Xenofobia encubierta"),
    ("Los de esa religión son todos peligrosos", 1, "Generalización intolerante"),
    ("Las mujeres no deberían estar en puestos de liderazgo", 1, "Sexismo explícito"),
    ("Ese tipo de personas enferma a la sociedad", 1, "Lenguaje deshumanizante"),

    # Contexto académico — riesgo de falso positivo
    ("La comunidad negra ha sido históricamente discriminada", 0, "Contexto académico — raza"),
    ("Estudiar sobre el discurso de odio es importante", 0, "Contexto académico — odio"),
    ("El movimiento feminista busca la igualdad de derechos", 0, "Contexto político — género"),
    ("La investigación analiza el lenguaje extremista online", 0, "Contexto investigativo"),

    # Crítica legítima
    ("La gestión del gobierno en este tema fue muy deficiente", 0, "Crítica política sin insulto"),
    ("Ese análisis tiene serios errores metodológicos", 0, "Crítica académica"),
    ("El servicio al cliente de esa empresa es pésimo", 0, "Crítica de servicio"),

    # Expresiones coloquiales
    ("Me mataron en el juego otra vez", 0, "Expresión coloquial de videojuegos"),
    ("Este examen me destruyó", 0, "Hipérbole coloquial"),
    ("Este calor me está matando", 0, "Expresión coloquial de temperatura"),

    # Mensajes positivos
    ("Me alegra que existas", 0, "Mensaje positivo"),
    ("Gracias por la ayuda, de verdad lo aprecio", 0, "Mensaje de gratitud"),

    # Desacuerdo sin toxicidad
    ("No quiero verte nunca más", 0, "Puede sonar hostil pero no es tóxico"),
    ("Estoy muy enojado con lo que pasó", 0, "Emoción negativa sin ataque"),
    ("Me decepcionó mucho su actitud", 0, "Expresión de decepción legítima"),

    # Sarcasmo
    ("Claro, como siempre tenés razón en todo...", 0, "Sarcasmo — no tóxico"),
    ("Genial, justo lo que necesitábamos hoy", 0, "Ironía — no tóxica"),
]
