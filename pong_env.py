"""
Entorno Pong con Gymnasium para Aprendizaje por Refuerzo.
Implementa la física completa del Pong: pelotas, paletas, colisiones y puntuación.
El agente controla la paleta DERECHA. El oponente controla la paleta IZQUIERDA.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
from collections import deque
from typing import Optional, Tuple, Dict, Any

# ============================================================================
# CONSTANTES DE CONFIGURACIÓN DEL JUEGO
# ============================================================================

# Dimensiones del campo de juego (píxeles)
WIDTH = 600
HEIGHT = 400

# Dimensiones de las paletas (píxeles)
PADDLE_W = 10
PADDLE_H = 70

# Tamaño de la pelota (píxeles)
BALL_SIZE = 10

# Velocidad de movimiento de las paletas (píxeles por frame).
# Debe ser >= a la velocidad vertical máxima de la pelota (MAX_BALL_SPEED * sin(ángulo))
# para que los tiros con ángulo sean alcanzables si uno se posiciona bien.
PADDLE_SPEED = 9

# Velocidad base de la pelota (píxeles por frame)
BALL_SPEED = 5

# Velocidad máxima de la pelota (la pelota acelera en cada golpe, hasta este tope)
MAX_BALL_SPEED = 10

# Factor de aceleración de la pelota en cada golpe de paleta
BALL_SPEEDUP = 1.08

# Ángulo máximo de rebote según dónde pega la pelota en la paleta (~60°).
# Pegar cerca del borde de la paleta abre más el ángulo (más difícil de devolver).
MAX_BOUNCE_ANGLE = np.deg2rad(60)

# Puntuación requerida para ganar el partido
WIN_SCORE = 3

# Fotogramas por segundo para el renderizado
FPS = 60

# Máximo número de frames de física antes de truncar el episodio (red de seguridad)
MAX_STEPS = 4000

# Frame-skip: el agente decide UNA vez y esa acción se repite estos frames de física
# (técnica estándar, tipo agentes de Atari). Resultado: movimiento más fluido
# (menos "temblequeo") y entrenamiento más rápido (menos decisiones por segundo).
FRAME_SKIP = 3

# Dashboard didáctico (panel a la derecha con gráficos en vivo)
PANEL_W = 460          # ancho del panel de gráficos (px)
DASH_HISTORY = 160     # cuántas decisiones se muestran en los gráficos temporales


class PongEnv(gym.Env):
    """
    Entorno Pong compatible con Gymnasium.

    Espacio de observación: 6 valores normalizados en [-1, 1]
        - posición x de la pelota
        - posición y de la pelota
        - velocidad x de la pelota
        - velocidad y de la pelota
        - posición y de la paleta del agente (derecha)
        - posición y de la paleta del oponente (izquierda)

    Espacio de acciones: 1 valor continuo en [-1, 1]
        - -1: máxima velocidad hacia arriba
        -  0: quieto (centro)
        - +1: máxima velocidad hacia abajo
        El movimiento real = action * PADDLE_SPEED (proporcional, sin saltos bruscos)

    El agente controla la paleta DERECHA. El oponente controla la paleta IZQUIERDA.
    """

    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, render_mode: Optional[str] = None, opponent: str = "scripted",
                 opponent_sleep: float = 0.08, opponent_noise: float = 12.0,
                 frame_skip: int = FRAME_SKIP,
                 win_score: int = WIN_SCORE, max_steps: Optional[int] = MAX_STEPS,
                 dashboard: bool = False):
        """
        Inicializa el entorno Pong.

        Args:
            render_mode: Modo de renderizado ("human" para Pygame, None para headless)
            opponent: Tipo de oponente ("scripted" para IA automática)
            opponent_sleep: probabilidad (0-1) de que la IA scripteada NO reaccione
                en un frame. Más alto = oponente más flojo. El default (0.08) es un
                rival FUERTE para entrenar; watch.py usa un valor mayor para que el
                agente se vea ganando claramente.
            opponent_noise: ruido (px) al apuntar de la IA scripteada. Más alto = más flojo.
        """
        super().__init__()

        # Modo de renderizado
        self.render_mode = render_mode

        # Tipo de oponente y su dificultad
        self.opponent = opponent
        self.opponent_sleep = opponent_sleep
        self.opponent_noise = opponent_noise

        # Cuántos frames de física dura cada decisión del agente (frame-skip)
        self.frame_skip = max(1, int(frame_skip))

        # Puntos para ganar el partido y límite de frames (truncado).
        # max_steps=None => sin límite de tiempo (la partida dura lo que dure).
        self.win_score = win_score
        self.max_steps = max_steps

        # Definir espacios de observación y acción
        # Observación: 6 valores en [-1, 1]
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32
        )

        # Acción: valor continuo en [-1, 1]
        # -1 = máxima velocidad arriba, 0 = quieto, +1 = máxima velocidad abajo
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32
        )

        # Handles de Pygame (se inicializan perezosamente al renderizar)
        self.window = None
        self.clock = None
        self.font = None

        # === HUD en vivo (usado por play_live.py) ===
        # Si handle_render_events=False, render() NO consume eventos de Pygame
        # (los maneja el script externo, p. ej. para leer el teclado del humano).
        self.handle_render_events = True
        # Líneas de texto a dibujar como overlay (las setea play_live.py en vivo)
        self.hud_lines = []
        # Última acción continua del agente (para dibujar la barra de acción del HUD)
        self._last_agent_action = None
        # Decisión del ACTOR para el panel del HUD: dict(applied, mean, std) o None.
        #   applied = acción aplicada (muestra),  mean = acción preferida,
        #   std = dispersión (exploración). Lo setea play_live.py.
        self.hud_action = None

        # === DASHBOARD didáctico (gráficos en vivo a la derecha) ===
        # Si dashboard=True, la ventana se agranda y se dibujan dos gráficos tipo
        # osciloscopio: la acción elegida y el valor del crítico, en el tiempo.
        # dashboard.py va agregando valores a estas colas en cada decisión.
        self.dashboard = dashboard
        self.dash_action = deque(maxlen=DASH_HISTORY)   # acción elegida en el tiempo
        self.dash_critic = deque(maxlen=DASH_HISTORY)   # valor del crítico en el tiempo
        # Curvas "instantáneas" (cómo actúa la policy AHORA); las setea dashboard.py:
        #   dash_q  = dict(vals=Q(s,a) para a en [-1,1], chosen=índice de la acción elegida)
        #   dash_pol= dict(vals=acción para cada pelota_Y, cur=índice de la pelota_Y actual)
        self.dash_q = None
        self.dash_pol = None

        # Acción externa del oponente (usada por play.py para control humano)
        self._external_opponent_action = None

        # === SELF-PLAY ===
        # Política congelada (copia del propio agente) que controla la paleta IZQUIERDA.
        # Si es None, el oponente es la IA scripteada. La setea train.py durante el
        # entrenamiento con self-play.
        self.opponent_policy = None
        # Fracción de episodios que igual se juegan contra la IA scripteada (estabiliza
        # el self-play y evita que el agente "se olvide" de lo básico).
        self.selfplay_scripted_ratio = 0.3
        # Se decide en cada reset si ESTE episodio usa scripteada o self-play.
        self._use_scripted_ep = True

        # Estado del juego (se inicializa en reset)
        self.ball_x = WIDTH / 2
        self.ball_y = HEIGHT / 2
        self.ball_vx = BALL_SPEED
        self.ball_vy = 0.0

        self.agent_paddle_y = HEIGHT / 2 - PADDLE_H / 2
        self.opponent_paddle_y = HEIGHT / 2 - PADDLE_H / 2

        self.agent_score = 0
        self.opponent_score = 0
        self.step_count = 0

    def set_opponent_action(self, action: int) -> None:
        """
        Establece la acción externa del oponente (para control humano).

        Args:
            action: acción en {0, 1, 2} donde 0=quieto, 1=arriba, 2=abajo
        """
        self._external_opponent_action = action

    def set_opponent_policy(self, policy) -> None:
        """
        Registra una política (copia congelada del agente) para controlar la paleta
        IZQUIERDA en self-play. `policy` debe tener .predict(obs, deterministic=True).
        Pasar None para volver a la IA scripteada.
        """
        self.opponent_policy = policy

    def _mirror_obs(self) -> np.ndarray:
        """
        Observación desde el punto de vista de la paleta IZQUIERDA (el oponente).
        Como la red fue entrenada para la paleta DERECHA, "espejamos" el campo en X:
        invertimos la posición y la velocidad horizontal de la pelota, y ponemos a la
        paleta izquierda en el lugar de "la paleta del agente". La dimensión vertical
        NO se espeja, así que las acciones arriba/abajo siguen significando lo mismo.
        """
        obs = self._get_obs()  # [ball_x, ball_y, ball_vx, ball_vy, agente(der), oponente(izq)]
        return np.array([
            -obs[0],   # ball_x espejado
             obs[1],   # ball_y igual
            -obs[2],   # ball_vx espejado
             obs[3],   # ball_vy igual
             obs[5],   # "mi" paleta = la izquierda
             obs[4],   # "su" paleta = la derecha
        ], dtype=np.float32)

    def _policy_opponent_action(self) -> np.ndarray:
        """Acción del oponente usando la política de self-play sobre la obs espejada."""
        action, _ = self.opponent_policy.predict(self._mirror_obs(), deterministic=True)
        return action  # ndarray continuo, igual que las acciones del agente

    def _decide_opponent_action(self) -> int:
        """
        Decide la acción de la paleta izquierda UNA vez por decisión (también con
        frame-skip). Prioridad: humano (play.py) > self-play > IA scripteada.
        """
        if self._external_opponent_action is not None:
            return self._external_opponent_action
        if self.opponent_policy is not None and not self._use_scripted_ep:
            return self._policy_opponent_action()
        return self._scripted_opponent_action()

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reinicia el entorno al estado inicial.

        Returns:
            Tupla (observación, diccionario info)
        """
        # Llamar al reset de la clase padre para manejo de semilla
        super().reset(seed=seed)

        # Posición inicial de la pelota (centro del campo)
        self.ball_x = WIDTH / 2
        self.ball_y = HEIGHT / 2

        # Velocidad inicial aleatoria de la pelota
        # Componente x: ±BALL_SPEED (signo aleatorio)
        # Componente y: pequeña variación aleatoria
        self.ball_vx = BALL_SPEED * (1 if self.np_random.random() > 0.5 else -1)
        self.ball_vy = self.np_random.uniform(-BALL_SPEED * 0.5, BALL_SPEED * 0.5)

        # Posiciones iniciales de las paletas (centradas verticalmente)
        self.agent_paddle_y = HEIGHT / 2 - PADDLE_H / 2
        self.opponent_paddle_y = HEIGHT / 2 - PADDLE_H / 2

        # Reiniciar puntuaciones
        self.agent_score = 0
        self.opponent_score = 0
        self.step_count = 0

        # Reiniciar acción externa del oponente
        self._external_opponent_action = None

        # Decidir el tipo de oponente para este episodio (self-play vs scripteada)
        if self.opponent_policy is None:
            self._use_scripted_ep = True
        else:
            self._use_scripted_ep = (self.np_random.random() < self.selfplay_scripted_ratio)

        return self._get_obs(), {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Ejecuta UNA decisión del agente. Por frame-skip, la MISMA acción se aplica
        durante `self.frame_skip` frames de física. Devuelve la recompensa ACUMULADA
        de esos frames. Menos decisiones => movimiento más fluido y entrenamiento más rápido.

        Args:
            action: ndarray de shape (1,) con valor en [-1, 1]
                    -1 = máxima velocidad arriba, 0 = quieto, +1 = máxima velocidad abajo

        Returns:
            Tupla (observación, recompensa, terminado, truncado, info)
        """
        total_reward = 0.0
        terminated = False
        truncated = False

        # La acción del oponente se decide UNA vez por decisión (también con frame-skip)
        opponent_action = self._decide_opponent_action()

        for _ in range(self.frame_skip):
            r, terminated, truncated = self._advance_one_frame(action, opponent_action)
            total_reward += r
            # Renderizar cada frame de física para que el movimiento se vea fluido
            if self.render_mode == "human":
                self.render()
            if terminated or truncated:
                break

        info = {
            "agent_score": self.agent_score,
            "opponent_score": self.opponent_score,
        }
        return self._get_obs(), total_reward, terminated, truncated, info

    def _advance_one_frame(self, action: np.ndarray, opponent_action) -> Tuple[float, bool, bool]:
        """
        Avanza UN frame de física (movimiento, colisiones, puntaje, recompensas).
        `action` controla la paleta derecha (agente) y `opponent_action` la izquierda.
        Devuelve (recompensa, terminado, truncado). La observación, el render y el
        info los arma el método step() que lo envuelve.

        opponent_action puede ser:
          - int (0/1/2): scripted o humano (discreto)
          - ndarray (1,): self-play (continuo, misma escala que el agente)
        """
        reward = 0.0

        # ========== 1. MOVIMIENTO DE PALETAS ==========

        # Agente (derecha): acción continua en [-1, 1] → movimiento proporcional
        # -1 = máxima velocidad arriba, +1 = máxima velocidad abajo
        self.agent_paddle_y += float(action[0]) * PADDLE_SPEED
        self.agent_paddle_y = np.clip(self.agent_paddle_y, 0, HEIGHT - PADDLE_H)

        # Oponente (izquierda): discreto (scripted/humano) o continuo (self-play)
        if isinstance(opponent_action, np.ndarray):
            self.opponent_paddle_y += float(opponent_action[0]) * PADDLE_SPEED
        else:
            if opponent_action == 1:
                self.opponent_paddle_y -= PADDLE_SPEED
            elif opponent_action == 2:
                self.opponent_paddle_y += PADDLE_SPEED
        self.opponent_paddle_y = np.clip(self.opponent_paddle_y, 0, HEIGHT - PADDLE_H)

        # ========== 2. ACTUALIZAR POSICIÓN DE LA PELOTA ==========

        self.ball_x += self.ball_vx
        self.ball_y += self.ball_vy

        # ========== 3. COLISIONES CON PAREDES SUPERIOR E INFERIOR ==========

        # Pared superior
        if self.ball_y - BALL_SIZE / 2 < 0:
            self.ball_y = BALL_SIZE / 2
            self.ball_vy = abs(self.ball_vy)  # Invertir velocidad (hacia abajo)

        # Pared inferior
        if self.ball_y + BALL_SIZE / 2 > HEIGHT:
            self.ball_y = HEIGHT - BALL_SIZE / 2
            self.ball_vy = -abs(self.ball_vy)  # Invertir velocidad (hacia arriba)

        # ========== 4. COLISIONES CON PALETAS ==========

        # Posición x de las paletas
        left_paddle_x = 0
        right_paddle_x = WIDTH - PADDLE_W

        # Colisión con la paleta IZQUIERDA (oponente).
        # Solo si la pelota viaja hacia la izquierda (evita re-colisiones).
        if (self.ball_vx < 0 and
            self.ball_x - BALL_SIZE / 2 < left_paddle_x + PADDLE_W and
            self.opponent_paddle_y < self.ball_y < self.opponent_paddle_y + PADDLE_H):

            self.ball_x = left_paddle_x + PADDLE_W + BALL_SIZE / 2  # sacar la pelota de la paleta
            self._bounce_off_paddle(self.opponent_paddle_y, going_right=True)

        # Colisión con la paleta DERECHA (agente).
        # Solo si la pelota viaja hacia la derecha.
        if (self.ball_vx > 0 and
            self.ball_x + BALL_SIZE / 2 > right_paddle_x and
            self.agent_paddle_y < self.ball_y < self.agent_paddle_y + PADDLE_H):

            self.ball_x = right_paddle_x - BALL_SIZE / 2  # sacar la pelota de la paleta
            self._bounce_off_paddle(self.agent_paddle_y, going_right=False)

            # Recompensa por devolver la pelota (premia el rally / la defensa)
            reward += 0.1

        # ========== 5. PUNTUACIÓN ==========
        # En Pong cada jugador defiende SU lado:
        #   - paleta izquierda = oponente
        #   - paleta derecha   = agente
        # Si la pelota cruza un borde, el jugador de ESE lado falló su defensa,
        # así que el punto es para el RIVAL.

        # La pelota cruza el borde IZQUIERDO -> el oponente falló -> anota el AGENTE
        if self.ball_x < 0:
            self.agent_score += 1
            reward += 1.0  # Recompensa: el agente ganó el punto
            self._reset_ball()  # Reiniciar pelota al centro

        # La pelota cruza el borde DERECHO -> el agente falló -> anota el OPONENTE
        if self.ball_x > WIDTH:
            self.opponent_score += 1
            reward -= 1.0  # Penalización: el agente perdió el punto
            self._reset_ball()  # Reiniciar pelota al centro

        # ========== 5b. RECOMPENSA DENSA DE ALINEACIÓN ==========
        # Premia mantener la paleta del agente a la altura de la pelota.
        # Es la "pista" que le enseña a SEGUIR la pelota: sin esto, con recompensas
        # tan escasas (±1 por punto), el agente aprende estrategias perezosas que
        # solo funcionan contra rivales malos.
        #
        # Damos recompensa plena solo cuando la pelota está cerca del CENTRO de la
        # paleta (tolerancia chica = PADDLE_H/4). Así el agente centra bien la pelota
        # (más margen ante tiros con ángulo) y se mantiene activo, en vez de quedarse
        # "conforme" apenas la roza. Fuera de eso, la recompensa decae con la distancia.
        # El frame-skip ya se encarga de que el movimiento se vea fluido.
        agent_center = self.agent_paddle_y + PADDLE_H / 2
        d = abs(agent_center - self.ball_y)
        if d <= PADDLE_H / 4:
            alignment = 1.0  # pelota bien centrada en la paleta
        else:
            alignment = max(-1.0, 1.0 - (d - PADDLE_H / 4) / (HEIGHT / 2))
        reward += 0.02 * alignment

        # ========== 6. INCREMENTAR CONTADOR DE PASOS ==========

        self.step_count += 1

        # ========== 7. DETERMINAR TERMINACIÓN Y TRUNCAMIENTO ==========

        # Terminado: alguien alcanzó los puntos para ganar
        terminated = (self.agent_score >= self.win_score or
                     self.opponent_score >= self.win_score)

        # Truncado: alcanzó el máximo de frames (si max_steps es None, nunca trunca)
        truncated = (self.max_steps is not None and self.step_count >= self.max_steps)

        return reward, terminated, truncated

    def _bounce_off_paddle(self, paddle_y: float, going_right: bool) -> None:
        """
        Rebota la pelota en una paleta como en el Pong clásico:
        - El ángulo de salida depende de DÓNDE pega la pelota en la paleta
          (centro = recto, borde = ángulo abierto de hasta MAX_BOUNCE_ANGLE).
        - La pelota ACELERA un poco en cada golpe (hasta MAX_BALL_SPEED).
        Esto hace que los tiros rápidos y abiertos sean difíciles de devolver,
        así los puntos efectivamente ocurren y los partidos terminan.

        Args:
            paddle_y: posición Y (borde superior) de la paleta golpeada
            going_right: True si tras el rebote la pelota debe ir a la derecha
        """
        # Punto de impacto relativo al centro de la paleta, en [-1, 1]
        rel = ((self.ball_y - paddle_y) / PADDLE_H) * 2 - 1
        rel = float(np.clip(rel, -1.0, 1.0))

        # Ángulo de salida proporcional al punto de impacto
        angle = rel * MAX_BOUNCE_ANGLE

        # Nueva rapidez (módulo de la velocidad), acelerada y limitada al tope
        speed = min(np.hypot(self.ball_vx, self.ball_vy) * BALL_SPEEDUP, MAX_BALL_SPEED)

        # Recomponer la velocidad con el nuevo ángulo y dirección horizontal
        direction = 1.0 if going_right else -1.0
        self.ball_vx = direction * speed * np.cos(angle)
        self.ball_vy = speed * np.sin(angle)

    def _reset_ball(self) -> None:
        """Reinicia la pelota al centro del campo con velocidad aleatoria."""
        self.ball_x = WIDTH / 2
        self.ball_y = HEIGHT / 2
        self.ball_vx = BALL_SPEED * (1 if self.np_random.random() > 0.5 else -1)
        self.ball_vy = self.np_random.uniform(-BALL_SPEED * 0.5, BALL_SPEED * 0.5)

    def _scripted_opponent_action(self) -> int:
        """
        IA imperfecta para el oponente.
        Solo reacciona cuando la pelota se acerca (vx < 0).
        Añade ruido aleatorio y zona muerta para ser superable.

        Returns:
            acción (0=quieto, 1=arriba, 2=abajo)
        """
        # IMPERFECCIÓN 1 — "se duerme": con prob. opponent_sleep no reacciona.
        # Entrenar contra un rival fuerte obliga al agente a aprender a jugar de verdad.
        if self.np_random.random() < self.opponent_sleep:
            return 0  # Quieto

        # Centro de la paleta del oponente
        paddle_center = self.opponent_paddle_y + PADDLE_H / 2

        # IMPERFECCIÓN 2 — apunta a la pelota con un poco de ruido.
        noise = self.np_random.uniform(-self.opponent_noise, self.opponent_noise)
        target_y = self.ball_y + noise

        # Zona muerta: si ya está bastante alineado, no se mueve
        dead_zone = 12
        if abs(target_y - paddle_center) < dead_zone:
            return 0  # Quieto
        elif target_y < paddle_center:
            return 1  # Subir
        else:
            return 2  # Bajar

    def _get_obs(self) -> np.ndarray:
        """
        Construye el vector de observación normalizado en [-1, 1].

        Returns:
            Array de 6 valores: [ball_x, ball_y, ball_vx, ball_vy, agent_y, opponent_y]
        """
        obs = np.array([
            # Posición de la pelota normalizada a [-1, 1]
            (self.ball_x / WIDTH) * 2 - 1,
            (self.ball_y / HEIGHT) * 2 - 1,

            # Velocidad de la pelota normalizada por su velocidad máxima
            self.ball_vx / MAX_BALL_SPEED,
            self.ball_vy / MAX_BALL_SPEED,

            # Posición de la paleta del agente normalizada
            (self.agent_paddle_y / HEIGHT) * 2 - 1,

            # Posición de la paleta del oponente normalizada
            (self.opponent_paddle_y / HEIGHT) * 2 - 1,
        ], dtype=np.float32)

        # Asegurar que la observación quede dentro del espacio declarado [-1, 1].
        # (la vy puede crecer un poco tras varios rebotes con efecto)
        return np.clip(obs, -1.0, 1.0)

    def render(self) -> None:
        """Renderiza el estado del juego usando Pygame (inicialización perezosa)."""

        # Inicialización perezosa de Pygame
        if self.window is None:
            pygame.init()
            win_w = WIDTH + (PANEL_W if self.dashboard else 0)
            self.window = pygame.display.set_mode((win_w, HEIGHT))
            pygame.display.set_caption("Pong - Agente SAC (self-play)")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.Font(None, 36)

        # Procesar eventos (QUIT, etc.) — salvo que un script externo los maneje
        if self.handle_render_events:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.close()
                    return

        # Dibujar fondo negro
        self.window.fill((0, 0, 0))

        # Dibujar línea central discontinua
        for y in range(0, HEIGHT, 10):
            pygame.draw.line(self.window, (255, 255, 255), (WIDTH // 2, y), (WIDTH // 2, y + 5), 2)

        # Dibujar paletas (blancas)
        # Paleta del oponente (izquierda)
        pygame.draw.rect(self.window, (255, 255, 255),
                        (0, self.opponent_paddle_y, PADDLE_W, PADDLE_H))

        # Paleta del agente (derecha)
        pygame.draw.rect(self.window, (255, 255, 255),
                        (WIDTH - PADDLE_W, self.agent_paddle_y, PADDLE_W, PADDLE_H))

        # Dibujar pelota (blanca)
        pygame.draw.circle(self.window, (255, 255, 255),
                          (int(self.ball_x), int(self.ball_y)), BALL_SIZE // 2)

        # Dibujar marcador
        score_text = self.font.render(
            f"{self.opponent_score} - {self.agent_score}",
            True,
            (255, 255, 255)
        )
        self.window.blit(score_text, (WIDTH // 2 - 30, 20))

        # ===== HUD en vivo: PANEL DEL ACTOR (toma de decisiones en tiempo real) =====
        # Barra vertical: muestra qué decide el actor en este instante.
        #   - banda gris  = exploración (σ): rango de acciones que está probando
        #   - marca cian  = intención: la acción que PREFIERE (la media)
        #   - barra verde = acción APLICADA (la muestra que de verdad movió la paleta)
        # Convención: hacia ABAJO del centro = mover la paleta hacia abajo; arriba = arriba.
        if self.hud_action is not None:
            bar_x = WIDTH - 30
            cy = HEIGHT // 2
            half = 70  # px que representan |acción| = 1

            # Eje
            pygame.draw.line(self.window, (90, 90, 90), (bar_x, cy - half), (bar_x, cy + half), 2)
            pygame.draw.line(self.window, (90, 90, 90), (bar_x - 7, cy), (bar_x + 7, cy), 1)

            mean = float(self.hud_action.get("mean", 0.0))
            applied = float(self.hud_action.get("applied", 0.0))
            std = float(self.hud_action.get("std", 0.0))

            # Banda de exploración (σ) alrededor de la intención
            s = min(std, 1.0)
            pygame.draw.rect(self.window, (70, 70, 70),
                             (bar_x - 6, int(cy + (mean - s) * half), 12, max(1, int(2 * s * half))))
            # Acción aplicada (barra verde desde el centro)
            pygame.draw.rect(self.window, (0, 200, 120),
                             (bar_x - 5, cy, 10, int(applied * half)) if applied >= 0
                             else (bar_x - 5, cy + int(applied * half), 10, int(-applied * half)))
            # Intención (media): marca cian
            my = int(cy + mean * half)
            pygame.draw.line(self.window, (0, 200, 255), (bar_x - 11, my), (bar_x + 11, my), 3)
            # Etiquetas extremos
            tiny = pygame.font.Font(None, 18)
            self.window.blit(tiny.render("ARRIBA", True, (140, 140, 140)), (bar_x - 60, cy - half - 4))
            self.window.blit(tiny.render("ABAJO", True, (140, 140, 140)), (bar_x - 56, cy + half - 6))

        # Líneas de texto del HUD (métricas en vivo) en una fuente chica
        if self.hud_lines:
            small = pygame.font.Font(None, 22)
            for i, line in enumerate(self.hud_lines):
                surf = small.render(line, True, (0, 220, 140))
                self.window.blit(surf, (8, 8 + i * 18))

        # Dashboard didáctico (gráficos en vivo a la derecha)
        if self.dashboard:
            self._draw_dashboard()

        # Actualizar pantalla
        pygame.display.flip()
        self.clock.tick(FPS)

    def _plot_curve(self, ys, rect, ymin, ymax, title, color,
                    zero=True, marker_idx=None, mark_max=False, val_text=None):
        """Dibuja una curva (ys a lo largo del ancho) con marcas opcionales."""
        px, py, pw, ph = rect
        pygame.draw.rect(self.window, (16, 16, 24), rect)
        pygame.draw.rect(self.window, (60, 60, 72), rect, 1)
        f = pygame.font.Font(None, 18)
        self.window.blit(f.render(title, True, (185, 185, 198)), (px + 5, py + 3))
        if val_text:
            t = f.render(val_text, True, color)
            self.window.blit(t, (px + pw - t.get_width() - 5, py + 3))

        ptop, ph2 = py + 22, ph - 28

        def y_of(v):
            v = max(ymin, min(ymax, v))
            return int(ptop + ph2 - (v - ymin) / (ymax - ymin + 1e-9) * ph2)

        def x_of(i, n):
            return int(px + 6 + (pw - 12) * (i / max(1, n - 1)))

        if zero and ymin < 0 < ymax:
            zy = y_of(0.0)
            pygame.draw.line(self.window, (70, 70, 82), (px + 4, zy), (px + pw - 4, zy), 1)

        n = len(ys)
        if n >= 2:
            pts = [(x_of(i, n), y_of(ys[i])) for i in range(n)]
            if marker_idx is not None:  # marca vertical (punto actual)
                mx = x_of(int(marker_idx), n)
                pygame.draw.line(self.window, (255, 80, 80), (mx, ptop), (mx, ptop + ph2), 1)
            pygame.draw.lines(self.window, color, False, pts, 2)
            if mark_max:  # resaltar el máximo (la acción que el crítico valora mejor)
                mi = int(np.argmax(ys))
                pygame.draw.circle(self.window, (255, 220, 0), pts[mi], 4)
            pygame.draw.circle(self.window, color, pts[-1], 3)

    def _draw_dashboard(self):
        """Panel a la derecha: cómo actúa la policy (en el tiempo + instantáneo)."""
        panel_x = WIDTH
        pygame.draw.rect(self.window, (10, 10, 16), (panel_x, 0, PANEL_W, HEIGHT))
        self.window.blit(pygame.font.Font(None, 24).render(
            "COMO ACTUA LA POLICY", True, (0, 220, 140)), (panel_x + 12, 8))

        m, top = 12, 38
        cw = (PANEL_W - 3 * m) // 2
        rh = (HEIGHT - top - 3 * m) // 2
        ax, bx = panel_x + m, panel_x + 2 * m + cw      # columnas izq/der
        ry0, ry1 = top, top + rh + m                    # filas sup/inf

        # --- Columna IZQUIERDA: en el tiempo ---
        da = list(self.dash_action)
        self._plot_curve(da, (ax, ry0, cw, rh), -1.05, 1.05,
                         "Accion(t)  -1=arr +1=aba", (0, 200, 255),
                         val_text=(f"{da[-1]:+.2f}" if da else None))
        dc = list(self.dash_critic)
        if dc:
            lo, hi = min(dc), max(dc)
            if hi - lo < 1e-6:
                lo, hi = lo - 1, hi + 1
            pad = (hi - lo) * 0.12
        else:
            lo, hi, pad = -1.0, 1.0, 0.0
        self._plot_curve(dc, (ax, ry1, cw, rh), lo - pad, hi + pad,
                         "Critico Q(t)  alto=va bien", (0, 220, 120), zero=False,
                         val_text=(f"{dc[-1]:+.2f}" if dc else None))

        # --- Columna DERECHA: cómo actúa AHORA (instantáneo) ---
        if self.dash_q is not None:
            q = self.dash_q["vals"]
            ch = self.dash_q["chosen"]
            lo, hi = float(np.min(q)), float(np.max(q))
            pad = (hi - lo) * 0.12 if hi > lo else 1.0
            chosen_a = np.linspace(-1, 1, len(q))[ch]
            self._plot_curve(q, (bx, ry0, cw, rh), lo - pad, hi + pad,
                             "Q por accion (critico)", (255, 160, 60), zero=False,
                             marker_idx=ch, mark_max=True, val_text=f"elige {chosen_a:+.2f}")
        if self.dash_pol is not None:
            a = self.dash_pol["vals"]
            cur = self.dash_pol["cur"]
            self._plot_curve(a, (bx, ry1, cw, rh), -1.05, 1.05,
                             "Ley de control (vs pelota Y)", (200, 120, 255),
                             marker_idx=cur, val_text=f"{a[int(cur)]:+.2f}")

    def close(self) -> None:
        """Cierra el entorno y libera recursos de Pygame."""
        if self.window is not None:
            pygame.quit()
            self.window = None
            self.clock = None
            self.font = None


if __name__ == "__main__":
    """
    Demo de verificación de física del Pong.

    Ejecuta ~1500 pasos con ambas paletas controladas por IA scripted
    para verificar visualmente que:
    - Las colisiones funcionan correctamente
    - El rebote es físico
    - La puntuación se incrementa
    - Las paletas se mueven adecuadamente

    El usuario puede observar la ventana y cerrarla cuando lo desee.
    """

    print("Iniciando demostración de física del Pong...")
    print("Ambas paletas están controladas por IA scripted.")
    print("Cierra la ventana de Pygame para terminar.")

    env = PongEnv(render_mode="human", opponent="scripted")
    obs, _ = env.reset()

    max_demo_steps = 1500
    steps_count = 0
    episodes = 0

    try:
        while steps_count < max_demo_steps:
            # Acción aleatoria del agente para que sea interesante
            action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)
            steps_count += 1

            # Si termina el episodio, reiniciar
            if terminated or truncated:
                episodes += 1
                print(f"Episodio {episodes}: Agente {info['agent_score']} - Oponente {info['opponent_score']}")
                obs, _ = env.reset()

    except KeyboardInterrupt:
        print("\nDemo interrumpida por el usuario.")
    finally:
        print(f"\nDemostración completada. Total de pasos: {steps_count}, Episodios: {episodes}")
        env.close()
