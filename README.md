# Pong + Agente DQN - Proyecto de Aprendizaje por Refuerzo

Un juego Pong completamente implementado con física realista y un agente de aprendizaje por refuerzo (Deep Q-Network) que aprende a jugar de forma automática.

## Descripción del Proyecto

Este proyecto implementa:

1. **Entorno Pong** (`pong_env.py`): Un entorno compatible con Gymnasium que simula el clásico juego Pong con física realista, colisiones, puntuación y renderizado con Pygame.

2. **Agente DQN** (`train.py`): Entrena un agente usando el algoritmo Deep Q-Network (stable-baselines3) contra una IA scripted. El agente aprende a maximizar su puntuación jugando miles de episodios.

3. **Modos de Juego**:
   - `play.py`: Juega tú contra el agente entrenado (controlas la paleta izquierda con ↑/↓)
   - `watch.py`: Observa cómo el agente juega contra la IA scripted

4. **Análisis**: Se genera automáticamente una gráfica de aprendizaje mostrando la evolución de la recompensa durante el entrenamiento.

## Instalación

```bash
cd /Users/valentinaborras/Desktop/ProyectosPersonales/pong

# Crear entorno virtual
python3 -m venv .venv

# Activar entorno virtual
source .venv/bin/activate

# Actualizar pip
pip install --upgrade pip

# Instalar dependencias
pip install -r requirements.txt
```

## Ejecución

### 1. Verificar Física (Opcional)
Ejecuta una demostración rápida para verificar que el juego funciona correctamente:

```bash
python pong_env.py
```

Se abrirá una ventana de Pygame mostrando a ambas paletas controladas por IA. Ciérrala cuando lo desees.

### 2. Entrenar el Agente

Para entrenar un nuevo agente (300,000 decisiones ≈ un par de minutos en CPU):

```bash
python train.py --timesteps 300000
```

Con estos parámetros el agente aprende a seguir la pelota de verdad: le gana
~98% a la IA moderada de `watch.py` y queda como un rival **difícil pero ganable**
para un humano (defiende casi todo y castiga los errores). La curva de aprendizaje
muestra la mejora.

Genera:
- `models/dqn_pong.zip`: Modelo entrenado
- `logs/monitor.csv`: Registro de episodios
- `learning_curve.png`: Gráfica de recompensas

Para un entrenamiento rápido (prueba):

```bash
python train.py --timesteps 5000
```

### 3. Ver al Agente Jugar

Observa cómo el agente juega contra la IA sin intervención:

```bash
python watch.py
```

### 4. Jugar Contra el Agente

¡Juega tú contra el agente entrenado! Partidos **a 5 puntos y sin límite de tiempo**.

```bash
python play.py
```

**Controles**:
- `↑` (Flecha arriba): mover tu paleta hacia arriba
- `↓` (Flecha abajo): mover tu paleta hacia abajo
- `ESC` o cerrar ventana: salir

Este es el modo para jugar "en serio": el agente usa siempre su mejor acción
(determinista), no entrena ni explora.

### 6. Dashboard de decisiones en vivo (didáctico)

Muestra el juego con 4 gráficos al costado. **En el tiempo:** la **acción** que elige
el actor y el **valor del crítico**. **Instantáneo (cómo funciona la policy ahora):**
**Q por acción** (el crítico evalúa todas las acciones y el actor elige el pico) y la
**ley de control** (qué acción tomaría según la posición de la pelota). No entrena ni
explora (no afecta al modelo). Ideal para la presentación.

```bash
python dashboard.py          # el agente juega solo contra la IA (manos libres)
python dashboard.py --human  # controlás vos la paleta izquierda con ↑/↓
```

### 5. Jugar mientras el agente entrena EN VIVO (con HUD del actor)

Jugá contra el agente mientras entrena en tiempo real **solo con esta partida** (sin
self-play en paralelo), con un overlay que muestra cómo decide el actor:

```bash
python play_live.py
# entrena más por frame (aprende más rápido, va menos fluido):
python play_live.py --grad-steps 4
```

El HUD muestra el **panel del ACTOR** (barra a la derecha): la **intención** (acción
preferida, marca cian), la **acción aplicada** (la muestra, barra verde) y la
**exploración σ** (banda gris); más unas líneas con la dirección/magnitud de la
decisión, el valor del crítico (qué tan bien cree que va) y el progreso del
entrenamiento (updates y experiencias acumuladas). Al salir guarda lo aprendido.
Nota honesta: como aprende solo de tus partidas (pocos datos), la mejora es lenta —
la idea es **ver el proceso de entrenamiento y la toma de decisiones en vivo**.

## Archivos del Proyecto

| Archivo | Descripción |
|---------|-------------|
| `pong_env.py` | Entorno Gymnasium con física del Pong (acción continua), colisiones, puntuación, render y HUD |
| `train.py` | Entrenamiento del agente SAC con self-play y curva de aprendizaje |
| `play.py` | Modo interactivo: juega contra el agente entrenado |
| `watch.py` | Demostración: observa al agente vs IA scripted |
| `play_live.py` | Juega contra el agente mientras entrena en vivo, con HUD de la policy |
| `dashboard.py` | Demo didáctica: gráficos en vivo de la acción y el valor del crítico |
| `requirements.txt` | Dependencias del proyecto |
| `README.md` | Este archivo |

## Artefactos Generados

Después del entrenamiento:

- **`models/dqn_pong.zip`**: Modelo entrenado con pesos de la red neuronal (MLP policy)
- **`logs/monitor.csv`**: Archivo CSV con recompensas de cada episodio
- **`learning_curve.png`**: Gráfica mostrando recompensas y media móvil

## Detalles Técnicos

### Entorno (PongEnv)

- **Espacio de Observación**: 6 valores normalizados en [-1, 1]
  - Posición x, y de la pelota
  - Velocidad x, y de la pelota
  - Posición y de la paleta del agente (derecha)
  - Posición y de la paleta del oponente (izquierda)

- **Espacio de Acciones**: 3 acciones discretas
  - 0: Quieto
  - 1: Arriba
  - 2: Abajo

- **Recompensas**:
  - +1.0: cuando el agente anota un punto
  - -1.0: cuando el oponente anota un punto
  - +0.1: cuando el agente golpea la pelota
  - alineación: pequeño premio por mantener la paleta a la altura de la pelota
    (la "pista" densa que le enseña a seguirla; clave para que aprenda a jugar de verdad)
  - −0.002: pequeño costo por moverse (para que no tiemble cuando ya está alineado)

- **Frame-skip**: el agente decide cada 3 frames y repite esa acción (técnica tipo
  Atari) → movimiento más fluido y entrenamiento más rápido.

- **Dificultad del oponente**: `PongEnv(opponent_sleep=..., opponent_noise=...)`.
  El entrenamiento usa un rival fuerte; `watch.py` uno moderado para que se vea ganar al agente.

- **Física**:
  - Colisiones con paredes (superior/inferior)
  - Rebote en las paletas con ángulo según el punto de impacto (estilo Pong clásico)
  - La pelota acelera en cada golpe hasta un tope (así los rallies terminan)

### Agente DQN

Utiliza Deep Q-Learning con:
- **Red Neuronal**: MLP (Multi-Layer Perceptron)
- **Buffer de Experiencia**: 100,000 transiciones
- **Tasa de Aprendizaje**: 5e-4
- **Factor de Descuento (γ)**: 0.99
- **Exploración**: ε-greedy con decaimiento

## Notas Importantes

- El agente se entrena contra una **IA scripted imperfecta** que es superable
- Los scripts con GUI (`pong_env.py`, `play.py`, `watch.py`) requieren un display. Ejecutalos en tu Mac (no en un servidor sin pantalla)
- El entrenamiento es rápido: ~1-2 minutos en CPU para 250.000 pasos (no hace falta GPU)
- Si la ventana de Pygame no responde al teclado, asegúrate de que tiene el foco (hacé click en ella)

## Requisitos

- Python 3.12+
- Gymnasium 0.29.1
- Stable-Baselines3 2.3.2
- PyTorch
- Pygame 2.5.2
- Matplotlib
- Pandas

Todos se instalan automáticamente con `pip install -r requirements.txt`
