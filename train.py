"""
Script de entrenamiento del agente SAC para Pong.

Entrena un agente de aprendizaje por refuerzo usando Soft Actor-Critic (SAC).
SAC trabaja con espacio de acciones CONTINUO: la salida de la red es un valor en
[-1, 1] que se multiplica por PADDLE_SPEED, dando movimientos proporcionales y suaves
(sin el "choppy" de las acciones discretas up/down/stop del DQN original).

El agente controla la paleta DERECHA. Entrena contra la IA scripteada.

Genera:
  - models/sac_pong.zip: modelo entrenado
  - logs/monitor.csv: registro de episodios para gráficas
  - learning_curve.png: gráfica de recompensas y media móvil
"""

import argparse
import os
import tempfile
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from pong_env import PongEnv

# Usar backend Agg para matplotlib sin interfaz gráfica (headless)
matplotlib.use("Agg")


class SelfPlayCallback(BaseCallback):
    """
    Callback de SELF-PLAY. Cada `update_freq` pasos congela una copia del agente
    actual y la pone como rival (paleta izquierda) del entorno. Hasta la primera
    actualización, el rival es la IA scripteada (sirve de "arranque").
    """

    def __init__(self, pong_env: PongEnv, update_freq: int = 40000, verbose: int = 1):
        super().__init__(verbose)
        self.pong_env = pong_env          # referencia directa al PongEnv (no al Monitor)
        self.update_freq = update_freq
        self.last_update = 0
        self.n_updates = 0
        self.tmp_path = os.path.join(tempfile.gettempdir(), "selfplay_opponent.zip")

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_update >= self.update_freq:
            self.last_update = self.num_timesteps
            # Guardar el agente actual y recargarlo como rival CONGELADO (en CPU)
            self.model.save(self.tmp_path)
            frozen = SAC.load(self.tmp_path, device="cpu")
            self.pong_env.set_opponent_policy(frozen)
            self.n_updates += 1
            if self.verbose:
                print(f"[self-play] rival actualizado (#{self.n_updates}) en el paso {self.num_timesteps}")
        return True


def main():
    # ========== ARGUMENTOS DE LÍNEA DE COMANDOS ==========

    parser = argparse.ArgumentParser(
        description="Entrenar agente SAC para jugar Pong (con self-play)"
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=300000,
        help="Número total de pasos de entrenamiento (por defecto: 300000)"
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default="models/sac_pong.zip",
        help="Ruta donde guardar el modelo entrenado (por defecto: models/sac_pong.zip)"
    )
    parser.add_argument(
        "--no-selfplay",
        action="store_true",
        help="Desactivar self-play y entrenar solo contra la IA scripteada"
    )

    args = parser.parse_args()

    # ========== CREAR DIRECTORIOS ==========

    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    print(f"Entrenaremos durante {args.timesteps} pasos.")
    print(f"Modelo se guardará en: {args.save_path}")

    # ========== CREAR ENTORNO CON MONITOR ==========

    # PongEnv sin renderizado (headless).
    # Guardamos una referencia DIRECTA al PongEnv: el callback de self-play la usa
    # para registrar en el entorno la copia congelada del agente como rival.
    pong = PongEnv(render_mode=None, opponent="scripted")

    # Monitor: registra episodios en CSV para análisis posterior
    env = Monitor(pong, filename="logs/monitor.csv")

    # ========== CREAR AGENTE SAC ==========

    print("Creando agente SAC (Soft Actor-Critic)...")

    # SAC es un algoritmo off-policy actor-critic para acciones CONTINUAS:
    # - Actor: red que produce una distribución gaussiana sobre acciones en [-1, 1]
    # - Critic (x2): dos redes Q para estabilidad (toma el mínimo → conservador)
    # - Entropía automática: SAC maximiza recompensa + entropía de la política,
    #   lo que fomenta exploración sin parámetros manuales de epsilon
    # - Off-policy: reutiliza experiencias pasadas del replay buffer

    model = SAC(
        policy="MlpPolicy",   # Actor + Critics como MLPs (redes densas)
        env=env,
        verbose=1,

        # === HIPERPARÁMETROS ===

        learning_rate=3e-4,   # Adam LR estándar para SAC
        buffer_size=100000,   # Replay buffer: 100k transiciones
        learning_starts=1000, # Pasos de exploración aleatoria antes de entrenar
        batch_size=256,       # SAC usa batches más grandes que DQN para estabilidad
        gamma=0.99,           # Factor de descuento
        tau=0.005,            # Coeficiente de actualización suave de las redes objetivo
        ent_coef="auto",      # Entropía adaptativa: SAC ajusta sola el balance
                              # exploración/explotación (equivale a epsilon en DQN pero automático)
        train_freq=1,         # SAC entrena en cada paso (es off-policy, es barato)
        gradient_steps=1,     # Un paso de gradiente por step de entorno
    )

    # ========== CONFIGURAR SELF-PLAY ==========
    # Cada cierto tiempo, una copia congelada del agente pasa a ser el rival
    # (paleta izquierda). Así el agente entrena contra alguien tan bueno como él
    # y aprende a jugar de verdad (generaliza mejor a un humano).
    callback = None
    if not args.no_selfplay:
        update_freq = max(10000, args.timesteps // 8)  # ~8 actualizaciones de rival
        callback = SelfPlayCallback(pong, update_freq=update_freq)
        print(f"Self-play ACTIVADO (el rival se actualiza cada {update_freq} pasos).")
    else:
        print("Self-play DESACTIVADO: se entrena solo contra la IA scripteada.")

    print("Iniciando entrenamiento...")

    # ========== ENTRENAR ==========

    model.learn(
        total_timesteps=args.timesteps,
        progress_bar=True,  # Mostrar barra de progreso
        callback=callback,
    )

    print(f"\nEntrenamiento completado.")

    # ========== GUARDAR MODELO ==========

    model.save(args.save_path)
    print(f"Modelo guardado en: {args.save_path}")

    # ========== GENERAR GRÁFICA DE APRENDIZAJE ==========

    print("Generando gráfica de aprendizaje...")

    # Leer CSV de Monitor (tiene 2 líneas de encabezado por formato de SB3)
    monitor_df = pd.read_csv("logs/monitor.csv", skiprows=1)

    # 'r' = recompensa acumulada del episodio
    rewards = monitor_df["r"].values

    # Calcular media móvil (ventana de 20 episodios)
    # Suaviza las oscilaciones para ver la tendencia clara
    window = min(20, len(rewards) // 2)
    moving_avg = pd.Series(rewards).rolling(window=window, center=False).mean()

    # Crear figura
    plt.figure(figsize=(10, 6))
    plt.plot(rewards, alpha=0.5, label="Recompensa por episodio", linewidth=1)
    plt.plot(moving_avg, label=f"Media móvil (ventana={window})", linewidth=2, color="red")
    plt.xlabel("Número de episodio")
    plt.ylabel("Recompensa acumulada")
    plt.title("Curva de aprendizaje del agente SAC - Pong (acción continua)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Guardar gráfica
    plt.savefig("learning_curve.png", dpi=100)
    print("Gráfica guardada en: learning_curve.png")

    env.close()
    print("Entorno cerrado.")


if __name__ == "__main__":
    main()
