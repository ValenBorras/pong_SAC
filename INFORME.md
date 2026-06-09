# Informe del proyecto: Pong con Aprendizaje por Refuerzo

**Objetivo:** implementar un juego de Pong desde cero y entrenar un agente de
Aprendizaje por Refuerzo (RL) que aprenda a jugarlo, para después poder enfrentarlo
como humano. Proyecto para presentación de facultad.

---

## 1. Resumen ejecutivo

Construimos un Pong propio (física + render con Pygame) envuelto como entorno
**Gymnasium**, y entrenamos un agente que controla una de las paletas. El proyecto
**arrancó con DQN y acciones discretas** (arriba / abajo / quieto) y **terminó con
SAC y acciones continuas, entrenado con self-play**, más un modo que permite **jugar
contra el agente mientras este sigue entrenando en vivo**, con un HUD que muestra qué
está "pensando" la política.

El camino no fue lineal: hubo que corregir un bug de recompensa, rediseñar la física
para que los partidos terminaran, evitar que el agente se "hiciera el vago" contra un
rival débil, suavizar su movimiento, y finalmente cambiar de algoritmo. Este informe
documenta **todo** el proceso, el porqué de cada decisión, y cómo funciona el sistema
final.

---

## 2. Stack tecnológico

| Componente | Herramienta |
|---|---|
| Lenguaje | Python 3.12 |
| Juego / render | Pygame |
| Interfaz de entorno RL | Gymnasium (API `reset` / `step`) |
| Algoritmos de RL | Stable-Baselines3 (DQN → **SAC**) |
| Red neuronal | PyTorch (vía SB3, política MLP) |
| Gráficas | Matplotlib + Pandas |

**Estado vectorial, no píxeles:** el agente no "ve" la pantalla; recibe ~6 números
(posición/velocidad de la pelota y posición de las paletas). Esto hace que entrene
mucho más rápido que un agente que procesa imágenes.

---

## 3. Punto de partida: DQN + acciones discretas

La primera versión:

- **Acciones discretas:** 3 opciones (0 = quieto, 1 = arriba, 2 = abajo).
- **Algoritmo: DQN** (Deep Q-Network), que es el estándar para acciones discretas:
  aproxima con una red el "valor Q" de cada acción en cada estado y elige la mejor.
- **Rival:** una IA *scripteada* (sigue la pelota con algo de ruido/imperfección).

Esta versión funcionaba a nivel de "corre y entrena", pero al jugarla aparecieron
varios problemas que nos obligaron a iterar. Esa iteración es la parte más valiosa
del proyecto.

---

## 4. El recorrido: problemas encontrados y cómo se resolvieron

### 4.1. Bug crítico: la recompensa estaba invertida
**Síntoma:** el agente "aprendía pésimo" y el marcador del modo de juego mentía
(ganabas 5-0 y decía que ganaba el agente).

**Causa:** en Pong cada jugador defiende **su** lado. Si la pelota cruza el borde
izquierdo, el de la izquierda falló y el punto es del de la derecha. El código hacía
lo contrario: le daba el punto al que dejó pasar la pelota. Resultado: el agente
recibía **+1 por dejar pasar la pelota por su propio lado** y −1 por anotar →
literalmente aprendió a perder.

**Solución:** corregir la asignación de puntos. Esto arregló de un saque los dos
síntomas (el aprendizaje y el marcador).

### 4.2. Nadie anotaba nunca (problema de diseño del juego)
**Síntoma:** tras corregir la recompensa, los partidos terminaban 0-0 siempre (por
límite de tiempo). La pelota iba de 15 a 585 px y nunca cruzaba los bordes.

**Causa:** la pelota era lenta y casi horizontal; cualquier paleta la seguía sin
esfuerzo → rallies infinitos.

**Solución (física estilo Pong clásico):**
- **Rebote con ángulo:** el ángulo de salida depende de *dónde* pega la pelota en la
  paleta (centro = recto, borde = ángulo abierto).
- **Aceleración:** la pelota se acelera un poco en cada golpe (hasta un tope). Así los
  rallies escalan hasta que un tiro rápido y abierto no se puede devolver → se anotan
  puntos y los partidos terminan.

### 4.3. Inestabilidad al final del entrenamiento
**Síntoma:** la curva de aprendizaje subía y después se **desplomaba**.

**Causa:** *learning rate* demasiado alto para DQN en esta tarea.

**Solución:** bajar el learning rate y aumentar el intervalo de actualización de la
red objetivo. La curva pasó a converger de forma estable.

### 4.4. El agente era "malísimo" contra un humano (sobreajuste al rival débil)
**Síntoma:** ganaba ~96% contra la IA scripteada, pero un humano le ganaba fácil.

**Diagnóstico (con métricas):** medimos el **error de seguimiento** = distancia media
entre el centro de la paleta y la pelota. Daba **113 px** → ni siquiera estaba
siguiendo la pelota. Había aprendido una estrategia perezosa que solo funcionaba
porque la IA rival se "dormía" el 30% del tiempo. Contra un rival perfecto perdía el
~88%.

**Solución (tres cambios combinados):**
1. **Rival fuerte en el entrenamiento:** si entrenás contra alguien malo, aprendés
   mañas que no sirven contra alguien bueno.
2. **Recompensa densa de alineación:** un premio chico por mantener la paleta a la
   altura de la pelota. Es la "pista" que le enseña a seguirla, porque la recompensa
   de ±1 por punto es demasiado escasa.
3. **Frame-skip** (ver 4.5).

El error de seguimiento bajó de **113 px a ~12-20 px**.

### 4.5. Movimiento "trabado" (jerky)
**Síntoma:** la paleta temblaba (subía/bajaba un pixel constantemente).

**Causa:** con acciones discretas, al trackear pegado a la pelota el agente oscila
arriba/abajo en cada frame.

**Solución:** **frame-skip** — el agente decide una vez y esa acción se repite durante
3 frames de física (técnica estándar tipo Atari). Menos decisiones → trazos más
largos y suaves, y de paso entrena más rápido. El temblequeo por frame bajó de ~45% a
~12%.

### 4.6. "Se mueve lento / es pasivo"
**Síntoma:** el agente se quedaba quieto demasiado y reaccionaba tarde.

**Diagnóstico:** elegía "quieto" el ~60% del tiempo; además la velocidad de la paleta
(7) era menor que la velocidad vertical máxima de la pelota (8.7) → había tiros
**físicamente imposibles** de alcanzar.

**Solución:** subir la velocidad de la paleta (a 9, por encima de la vertical máxima
de la pelota), achicar la tolerancia de la recompensa de alineación (para que centre
mejor) y sacar un pequeño castigo por moverse que lo volvía vago.

---

## 5. Por qué pasamos de DQN a SAC

En el medio surgió la pregunta clave: *"¿no sería mejor SAC, siendo un problema
continuo?"*. La respuesta corta es que **el algoritmo se elige por el espacio de
ACCIONES, no por el de estados**:

| | En nuestro Pong | ¿Define el algoritmo? |
|---|---|---|
| **Observación / estado** | Continuo (posiciones, velocidades) | **No.** Cualquier red maneja estados continuos. |
| **Acción** | Era discreta (3 botones) → la pasamos a **continua** | **Sí.** |

- **DQN** solo sirve para **acciones discretas**.
- **SAC** (Soft Actor-Critic) sirve para **acciones continuas**.

Decidimos **pasar la acción a continua**: en vez de 3 botones, la red emite **un valor
en [-1, 1]** que se multiplica por la velocidad de la paleta. Esto da un movimiento
**proporcional y suave** (la paleta puede ir despacio o rápido), que elimina de raíz
el "choppy" de las acciones discretas. Como la acción pasó a ser continua, el
algoritmo correcto es **SAC**.

**Ventajas de SAC en este proyecto:**
- Movimiento naturalmente suave (acción continua).
- *Off-policy* + replay buffer: reutiliza experiencias (eficiente en datos).
- **Entropía automática:** SAC equilibra solo exploración/explotación (no hace falta
  ajustar un epsilon a mano como en DQN).
- Tiene un **crítico** que estima qué tan buena es la situación → lo aprovechamos para
  mostrarlo en el HUD.

**Costo:** SAC es **mucho más lento** de entrenar (ver sección 8).

---

## 6. El salto de calidad final: self-play

Aun con SAC, un humano juega distinto a cualquier rival scripteado, así que el agente
seguía sin generalizar del todo (*distribution shift*: entrenó contra una sola forma
de jugar). La solución de fondo es **self-play**:

> El rival (paleta izquierda) es una **copia congelada del propio agente**, que se
> actualiza cada cierto tiempo. Así el agente entrena contra alguien tan bueno y
> variado como él, y aprende a jugar de verdad (generaliza a un humano).

Es la misma idea con la que se entrenaron agentes que superan a humanos (AlphaGo,
OpenAI Five, etc.).

**¿Cómo controla la copia la paleta izquierda si la red fue entrenada para la
derecha?** Con una **observación espejada**: se invierte la posición y la velocidad
horizontal de la pelota, y se intercambian las paletas. La dimensión vertical NO se
espeja, así que "arriba/abajo" siguen significando lo mismo. Para la red, la paleta
izquierda "se ve a sí misma" como si fuera la derecha.

Para estabilizar, un **30% de los episodios** se siguen jugando contra la IA
scripteada (evita que el agente "se olvide" de lo básico y sirve de arranque mientras
todavía no hay una copia decente).

---

## 7. Cómo funciona el sistema final (arquitectura)

### 7.1. El entorno (`pong_env.py`, clase `PongEnv`)

**Observación — 6 valores normalizados a [-1, 1]:**
1. posición X de la pelota
2. posición Y de la pelota
3. velocidad X de la pelota
4. velocidad Y de la pelota
5. posición Y de la paleta del agente (derecha)
6. posición Y de la paleta del oponente (izquierda)

(Posiciones normalizadas con `(v/dim)*2-1`; velocidades divididas por la velocidad
máxima de la pelota. Normalizar es clave para que la red aprenda rápido y estable.)

**Acción — continua, `Box(-1, 1, shape=(1,))`:**
- −1 = máxima velocidad hacia arriba, 0 = quieto, +1 = máxima velocidad hacia abajo.
- Movimiento real de la paleta = `acción × PADDLE_SPEED`.

**Física (constantes actuales):**
- Campo 600×400, paletas 10×70, pelota 10 px.
- `PADDLE_SPEED = 9`, `BALL_SPEED = 5`, `MAX_BALL_SPEED = 10`, aceleración `×1.08` por
  golpe, ángulo máximo de rebote `60°`. (Como 10·sin60° ≈ 8.7 < 9, todo tiro es
  alcanzable si uno se posiciona bien → los puntos se ganan por **posicionamiento**,
  no por tiros imposibles.)
- Colisiones: paredes superior/inferior invierten la velocidad vertical; las paletas
  rebotan con ángulo según el punto de impacto y aceleran la pelota.
- `WIN_SCORE = 3` (partido a 3 puntos). `MAX_STEPS = 4000` frames (red de seguridad
  para truncar).

**Recompensa (lo que el agente intenta maximizar):**
| Evento | Recompensa |
|---|---|
| Anota un punto | **+1.0** |
| Le anotan | **−1.0** |
| Devuelve la pelota (golpe) | **+0.1** |
| Alineación con la pelota (densa, cada paso) | **+0.02 × alineación** |

La "alineación" vale 1 cuando la pelota está bien centrada en la paleta (dentro de
`PADDLE_H/4`) y decae con la distancia. Es la pista que enseña a seguir la pelota.

**Frame-skip = 3:** cada decisión del agente se aplica durante 3 frames de física
→ movimiento más fluido y entrenamiento más rápido.

### 7.2. El agente (SAC)

Política `MlpPolicy` (red densa). SAC mantiene:
- un **actor** (decide la acción continua),
- **dos críticos** (estiman el valor Q; se toma el mínimo para ser conservador),
- una **temperatura de entropía** que se ajusta sola.

Hiperparámetros (`train.py`): `learning_rate=3e-4`, `buffer_size=100000`,
`batch_size=256`, `gamma=0.99`, `tau=0.005`, `ent_coef="auto"`, `train_freq=1`,
`gradient_steps=1`.

### 7.3. Self-play (`SelfPlayCallback` en `train.py`)

Cada cierto número de pasos, el callback **congela una copia** del agente actual y la
registra como rival del entorno (vía `set_opponent_policy`). El entorno usa esa copia
sobre la **observación espejada** para mover la paleta izquierda. Mientras tanto, un
30% de los episodios usan la IA scripteada.

---

## 8. Cómo se entrena

```bash
# (con el entorno virtual activado)
python train.py                      # 300.000 pasos por defecto, con self-play
python train.py --timesteps 150000   # menos pasos
python train.py --no-selfplay        # entrenar solo contra la IA scripteada
```

**Qué hace `train.py`:**
1. Crea el entorno (`PongEnv`) envuelto en `Monitor` (registra cada episodio).
2. Crea el agente **SAC**.
3. Activa el **self-play** (callback que actualiza al rival cada ~N pasos).
4. Entrena (`model.learn`).
5. Guarda el modelo en `models/sac_pong.zip`.
6. Genera la **curva de aprendizaje** (`learning_curve.png`) leyendo `logs/monitor.csv`.

**Tiempos (importante):** SAC es **~30× más lento** que DQN. En CPU corre a
**~100 pasos/segundo**; 150.000 pasos tardaron **~24 minutos**. (DQN hacía ~3200
pasos/s.) Esto se debe a que SAC actualiza actor + 2 críticos + entropía en cada paso,
y además el rival de self-play hace su propia predicción en cada decisión. Para
acelerar se puede entrenar cada varios pasos en vez de cada paso (`gradient_steps` /
`train_freq`), a costa de algo de eficiencia por muestra.

**La curva de aprendizaje** muestra la recompensa acumulada por episodio (y su media
móvil): sube en forma de "S" desde ~0 y se estabiliza en lo alto (~80), lo que indica
que el agente aprendió y convergió de forma estable.

---

## 9. Cómo se usa

```bash
python pong_env.py     # demo de física (verificación visual del juego)
python watch.py        # ver al agente jugar contra la IA scripteada
python play.py         # jugar vos (↑/↓) contra el agente (sin HUD)
python play_live.py    # jugar contra el agente MIENTRAS entrena, con HUD
```

- En **`play.py`** y **`play_live.py`** controlás la paleta **izquierda** con ↑/↓; el
  agente controla la derecha.
- La ventana de Pygame debe tener el foco para recibir el teclado.

---

## 10. `play_live.py`: entrenamiento en vivo + HUD (explicación completa)

### 10.1. Qué hace

Permite **jugar contra el agente mientras este entrena en tiempo real, usando SOLO los
datos de la partida contra vos** (no hay self-play en paralelo). Stable-Baselines3
corre `learn()` sobre el juego que estás jugando: cada jugada entra al *replay buffer*
y SAC toma minibatches de ahí para actualizar sus redes. Al salir, guarda lo aprendido
en `models/sac_pong.zip`.

El objetivo de este modo **no** es que el agente mejore rápido, sino **ver el proceso
de entrenamiento y la toma de decisiones del actor en vivo**.

> **Salvedad honesta:** como aprende solo de tus partidas, el ritmo humano genera
> **pocos datos** (~20 decisiones/s), así que la mejora es **lenta**. Es esperable y
> buscado. Con `--grad-steps N` se entrena más por frame (aprende algo más rápido, a
> costa de que el juego vaya menos fluido). Conviene tener un **backup** del modelo
> bueno por si una sesión le enseña mañas raras.

### 10.2. El HUD — qué significa cada dato

Lo central es el **panel del ACTOR** (barra vertical a la derecha), que muestra **cómo
decide la política en tiempo real**. El actor de SAC no da un número fijo: produce una
**distribución** sobre la acción continua (una media y una dispersión), y la acción que
de verdad se aplica es una **muestra** de esa distribución.

**Barra del actor (derecha):**

| Elemento | Color | Qué significa |
|---|---|---|
| **Intención** | marca **cian** | La acción que el actor *prefiere* (la **media** de su política). |
| **Acción aplicada** | barra **verde** | La **muestra** que de verdad movió la paleta este frame. |
| **Exploración (σ)** | banda **gris** | Cuánto está "probando" alrededor de su intención. Banda ancha = explora mucho; angosta = decidido. |

Hacia **abajo** del centro = mover la paleta hacia abajo; hacia **arriba** = arriba.
Cuando la marca cian y la barra verde **no coinciden**, estás viendo la **exploración
en acción** (la muestra se desvió de la intención).

**Texto (arriba a la izquierda):**

| Línea del HUD | Qué significa |
|---|---|
| `intencion (media): SUBIR/BAJAR X` | La acción preferida del actor y su magnitud. |
| `aplicada (muestra): SUBIR/BAJAR X` | La acción que realmente se ejecutó. |
| `exploracion σ: X` | La dispersión de la política (cuánto explora). |
| `critico Q≈±X.XX` | La estimación del **crítico** de cuánta recompensa futura espera: **alto/positivo = "voy bien"**; **bajo/negativo = "voy mal"**. Sube y baja según el rally. |
| `ENTRENANDO / juntando datos... updates: N  experiencias: B` | Estado del entrenamiento. `updates` = cuántas veces ajustó sus redes. `experiencias` (buffer) = cuántas jugadas acumuló (crece lento porque solo aprende de vos); pasa de "juntando datos..." a "ENTRENANDO" al superar el umbral mínimo. |
| `marcador  vos A - B agente` | El marcador del partido en curso. |

En conjunto, el HUD deja ver **en tiempo real la decisión del actor** (intención vs.
aplicada vs. exploración), **cuán bien cree que va** (crítico) y **cómo progresa el
entrenamiento** (updates, experiencias).

---

## 11. Resultados

Métricas del agente SAC + self-play (evaluado de forma automática, sin ventana):

| Rival | Resultado | Goles en contra |
|---|---|---|
| IA moderada (la de `watch.py`) | gana 40/40 | 1 en 40 partidos |
| Rival agresivo (tiros con ángulo, ~humano) | gana 40/40 | 0 |
| Rival **perfecto** (sigue la pelota sin error) | empata (0-0) | 0 |

- **Error de seguimiento ~12 px** (la paleta "cubre" la pelota; recordá que arrancó en
  113 px).
- **Movimiento suave** gracias a la acción continua + frame-skip.
- Contra un humano resulta un rival **difícil pero justo** (al inicio nos ganaba; tras
  todas las mejoras pasó a ganar la mayoría).

---

## 12. Estructura de archivos

```
pong/
├── pong_env.py        # Entorno Gymnasium: física + acción continua + render + HUD + self-play
├── train.py           # Entrenamiento SAC con self-play; guarda modelo y curva
├── play.py            # Jugar humano vs agente (sin HUD)
├── watch.py           # Demo: agente vs IA scripteada
├── play_live.py       # Jugar vs agente mientras entrena en vivo, con HUD
├── requirements.txt   # Dependencias
├── README.md          # Instalación y comandos
├── INFORME.md         # Este informe
├── models/sac_pong.zip    # Modelo entrenado (generado)
├── logs/monitor.csv       # Registro de episodios (generado)
└── learning_curve.png     # Curva de aprendizaje (generado)
```

---

## 13. Glosario (para defender en la presentación)

- **Aprendizaje por Refuerzo (RL):** un agente aprende a actuar maximizando una
  recompensa, por prueba y error.
- **Estado / Observación:** lo que el agente "ve" en cada instante (acá, 6 números).
- **Acción:** lo que el agente decide hacer (acá, una velocidad continua de paleta).
- **Recompensa:** la señal numérica que el agente intenta maximizar.
- **Política (policy):** la función (red neuronal) que mapea estado → acción.
- **DQN:** algoritmo de RL para **acciones discretas** (estima el valor de cada acción).
- **SAC (Soft Actor-Critic):** algoritmo de RL para **acciones continuas**; usa un
  actor, dos críticos y entropía automática.
- **Crítico:** red que estima qué tan buena es una situación (valor Q).
- **Replay buffer:** memoria de experiencias pasadas de la que el agente reaprende.
- **Off-policy:** puede aprender de experiencias viejas (no solo de la última jugada).
- **Frame-skip:** repetir cada decisión durante varios frames (movimiento suave + más
  rápido).
- **Self-play:** entrenar contra copias de uno mismo.
- **Distribution shift:** cuando el agente se enfrenta en producción (un humano) a algo
  distinto de lo que vio entrenando (una IA fija) y no generaliza.
- **Recompensa densa (shaping):** dar pistas frecuentes (alineación) además de la
  recompensa escasa (±1 por punto) para acelerar el aprendizaje.

---

## 14. Limitaciones y trabajo futuro

- **SAC es lento de entrenar** en CPU (~24 min para 150k pasos). Se podría acelerar
  reduciendo la frecuencia de actualización o usando GPU.
- El **entrenamiento en vivo** (`play_live.py`) aprende solo de tus partidas, así que
  mejora despacio por el bajo volumen de datos humanos; es a propósito, para ver el
  proceso. Si se quisiera mejora rápida habría que sumar datos (p. ej. self-play).
- Como `play_live.py` entrena mientras jugás, **conviene tener un backup** del modelo
  bueno por si una sesión le enseña mañas raras.
- Posibles extensiones: comparar DQN vs SAC en una misma gráfica, self-play con un
  *pool* de versiones pasadas (no solo la última), o aprender desde píxeles (CNN).
```
