"""
Script de demostración: observa al agente SAC entrenado jugar contra la IA scripted.

El agente controla la paleta DERECHA.
La IA scripted controla la paleta IZQUIERDA (sin intervención humana).

Permite observar cómo se comporta el agente entrenado sin participación del usuario.

Controles:
  - ESC o cerrar la ventana: salir
"""

import argparse
import pygame
from stable_baselines3 import SAC
from pong_env import PongEnv


def main():
    # ========== ARGUMENTOS DE LÍNEA DE COMANDOS ==========

    parser = argparse.ArgumentParser(
        description="Observar al agente SAC jugar Pong contra IA scripted"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/sac_pong.zip",
        help="Ruta del modelo entrenado a cargar (por defecto: models/sac_pong.zip)"
    )

    args = parser.parse_args()

    print(f"Cargando modelo desde: {args.model_path}")

    # ========== CARGAR MODELO ==========

    model = SAC.load(args.model_path)

    print("Modelo cargado correctamente.")

    # ========== CREAR ENTORNO ==========

    # Renderizado activado para mostrar el juego
    # opponent="scripted": ambas paletas controladas por IA
    # Oponente MODERADO (más flojo que el de entrenamiento) para que en la demo
    # se vea claramente al agente ganando, en vez de un rally interminable.
    env = PongEnv(render_mode="human", opponent="scripted",
                  opponent_sleep=0.40, opponent_noise=30.0)
    obs, _ = env.reset()

    print("\n=== DEMOSTRACIÓN ===")
    print("Agente (paleta DERECHA) vs IA scripted (paleta IZQUIERDA)")
    print("ESC o cerrar ventana para salir")
    print("===================\n")

    # Inicializar Pygame para lectura de eventos
    pygame.init()

    episodes = 0
    done = False

    try:
        while not done:
            # ========== PROCESAR EVENTOS ==========

            # Permitir cerrar ventana o presionar ESC para salir
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    done = True
                    break
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        done = True
                        break

            if done:
                break

            # ========== OBTENER ACCIÓN DEL AGENTE ==========

            # El agente predice su acción basándose en la observación actual
            # deterministic=True: usa la mejor acción sin exploración aleatoria
            action, _ = model.predict(obs, deterministic=True)

            # ========== EJECUTAR PASO ==========

            # El oponente (paleta izquierda) es controlado automáticamente
            # por la IA scripted del entorno (no intervenimos manualmente)
            obs, reward, terminated, truncated, info = env.step(action)

            # ========== MANEJAR FIN DE EPISODIO ==========

            if terminated or truncated:
                episodes += 1

                # Mostrar resultado del episodio
                agent_score = info["agent_score"]
                opponent_score = info["opponent_score"]

                print(f"Episodio {episodes}: Agente {agent_score} - IA Scripted {opponent_score}")

                # El partido terminó: gana quien tenga más puntos
                if agent_score > opponent_score:
                    print("  → ¡El agente ganó!")
                else:
                    print("  → ¡La IA scripted ganó!")

                # Reiniciar para el siguiente episodio
                obs, _ = env.reset()

    except KeyboardInterrupt:
        print("\nDemostración interrumpida por el usuario.")
    finally:
        print("Cerrando entorno...")
        env.close()
        pygame.quit()
        print("Listo.")


if __name__ == "__main__":
    main()
