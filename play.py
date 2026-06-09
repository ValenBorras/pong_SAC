"""
Script de juego interactivo: juega contra el agente DQN entrenado.

El usuario controla la paleta IZQUIERDA (oponente) con las flechas del teclado:
  - Flecha ARRIBA (↑): mover paleta hacia arriba
  - Flecha ABAJO (↓): mover paleta hacia abajo
  - ESC o CERRAR VENTANA: salir

El agente controla la paleta DERECHA y usa el modelo entrenado.
La ventana de Pygame debe tener el foco para recibir las pulsaciones de teclas.

IMPORTANTE: Este script abre una interfaz gráfica con Pygame.
Solo ejecutarlo si tienes un display disponible.
"""

import argparse
import pygame
from stable_baselines3 import SAC
from pong_env import PongEnv


def main():
    # ========== ARGUMENTOS DE LÍNEA DE COMANDOS ==========

    parser = argparse.ArgumentParser(
        description="Jugar contra el agente DQN entrenado en Pong"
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

    # Renderizado activado para mostrar el juego.
    # Partido a 5 puntos y SIN límite de tiempo (max_steps=None => no se trunca).
    env = PongEnv(render_mode="human", opponent="scripted",
                  win_score=5, max_steps=None)
    obs, _ = env.reset()

    print("\n=== CONTROLES ===")
    print("Tu paleta (IZQUIERDA):")
    print("  ↑ Flecha ARRIBA  : mover arriba")
    print("  ↓ Flecha ABAJO   : mover abajo")
    print("  ESC o cerrar ventana: salir")
    print("Agente controla la paleta DERECHA")
    print("================\n")

    # Inicializar Pygame para lectura de teclado
    pygame.init()

    episodes = 0
    done = False

    try:
        while not done:
            # ========== LEER ENTRADA DEL USUARIO ==========

            # Detectar teclas presionadas
            keys = pygame.key.get_pressed()

            # Mapear teclas a acciones del oponente (paleta izquierda)
            # en rango {0, 1, 2}: 0=quieto, 1=arriba, 2=abajo
            if keys[pygame.K_UP]:
                opponent_action = 1  # Arriba
            elif keys[pygame.K_DOWN]:
                opponent_action = 2  # Abajo
            else:
                opponent_action = 0  # Quieto (sin movimiento)

            # Establecer la acción del oponente en el entorno
            env.set_opponent_action(opponent_action)

            # Procesar eventos (cerrar ventana, ESC)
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
            # deterministic=True: usa la mejor acción (sin exploración aleatoria)
            action, _ = model.predict(obs, deterministic=True)

            # ========== EJECUTAR PASO ==========

            obs, reward, terminated, truncated, info = env.step(action)

            # ========== MANEJAR FIN DE EPISODIO ==========

            if terminated or truncated:
                episodes += 1

                # Mostrar resultado del episodio
                agent_score = info["agent_score"]
                opponent_score = info["opponent_score"]

                print(f"Episodio {episodes}: Tú {opponent_score} - Agente {agent_score}")

                # El partido terminó: gana quien tenga más puntos
                if opponent_score > agent_score:
                    print("  → ¡Ganaste!")
                else:
                    print("  → ¡El agente te ganó!")

                # Reiniciar para el siguiente episodio
                obs, _ = env.reset()

    except KeyboardInterrupt:
        print("\nJuego interrumpido por el usuario.")
    finally:
        print("Cerrando entorno...")
        env.close()
        pygame.quit()
        print("Listo.")


if __name__ == "__main__":
    main()
