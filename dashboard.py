"""
dashboard.py — Demo didáctica: el agente juega y se ve EN VIVO cómo actúa su policy.

Al lado del juego se dibujan 4 gráficos:
  EN EL TIEMPO (osciloscopio):
   - "Acción(t)": qué decide en cada instante (-1 = arriba ... +1 = abajo).
   - "Crítico Q(t)": qué tan bien cree el agente que va (sube/baja con el rally).
  INSTANTÁNEO (cómo funciona la policy AHORA):
   - "Q por acción": el crítico evalúa TODAS las acciones posibles; el actor elige la
     de mayor valor (el pico amarillo). Muestra el mecanismo actor-crítico.
   - "Ley de control": la función aprendida: qué acción tomaría según la posición
     vertical de la pelota, con el punto actual marcado (raya roja).

NO entrena ni explora: usa siempre su mejor acción (determinista), así que no afecta
al modelo. Pensado para mostrar en la presentación.

Por defecto el agente juega contra la IA scripteada (manos libres para presentar).
Con --human controlás vos la paleta izquierda con ↑/↓.

Uso:
    python dashboard.py
    python dashboard.py --human
"""

import argparse
import numpy as np
import pygame
import torch
from stable_baselines3 import SAC

from pong_env import PongEnv


def critic_q(model, obs, action):
    """Valor Q del crítico (mínimo de los dos críticos) para el estado-acción actual."""
    try:
        obs_t = model.policy.obs_to_tensor(obs)[0]
        act_t = torch.as_tensor(np.asarray(action).reshape(1, -1)).float().to(model.device)
        with torch.no_grad():
            qs = model.critic(obs_t, act_t)
            return float(torch.min(torch.cat(list(qs), dim=1)).item())
    except Exception:
        return 0.0


def q_over_actions(model, obs, grid=41):
    """Q(s,a) del crítico para TODA acción a en [-1,1] en el estado actual."""
    acts = np.linspace(-1, 1, grid).astype(np.float32)
    obs_b = np.tile(np.asarray(obs, dtype=np.float32), (grid, 1))
    obs_t = model.policy.obs_to_tensor(obs_b)[0]
    act_t = torch.as_tensor(acts.reshape(grid, 1)).to(model.device)
    with torch.no_grad():
        qs = model.critic(obs_t, act_t)
        q = torch.min(torch.stack(list(qs), dim=0), dim=0).values
    return q.reshape(-1).cpu().numpy()


def policy_over_bally(model, obs, grid=41):
    """Acción que tomaría el actor para cada posición vertical de la pelota (ley de control)."""
    grid_y = np.linspace(-1, 1, grid).astype(np.float32)
    obs_b = np.tile(np.asarray(obs, dtype=np.float32), (grid, 1))
    obs_b[:, 1] = grid_y  # índice 1 = pelota_Y normalizada
    obs_t = model.policy.obs_to_tensor(obs_b)[0]
    with torch.no_grad():
        mean, _, _ = model.actor.get_action_dist_params(obs_t)
        a = torch.tanh(mean)
    return a.reshape(-1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="Demo con dashboard de decisiones en vivo")
    parser.add_argument("--model-path", default="models/sac_pong.zip")
    parser.add_argument("--human", action="store_true",
                        help="Controlá vos la paleta izquierda con ↑/↓ (por defecto juega la IA)")
    parser.add_argument("--steps", type=int, default=0,
                        help="(debug) correr N decisiones y salir; 0 = sin límite")
    args = parser.parse_args()

    print(f"Cargando modelo desde: {args.model_path}")
    model = SAC.load(args.model_path)

    env = PongEnv(render_mode="human", dashboard=True,
                  opponent_sleep=0.40, opponent_noise=30.0,
                  win_score=5, max_steps=None)
    env.handle_render_events = False  # los eventos los manejamos en este script
    obs, _ = env.reset()
    pygame.init()

    if not args.steps:
        print("\n=== DASHBOARD DE DECISIONES EN VIVO ===")
        print("Izquierda: el juego.  Derecha: gráficos de la acción y del crítico.")
        if args.human:
            print("Controlás la paleta IZQUIERDA con ↑/↓.")
        print("ESC o cerrar ventana para salir.\n")

    done = False
    n = 0
    while not done:
        if pygame.display.get_init():
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    done = True
                elif e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                    done = True
            if args.human:
                keys = pygame.key.get_pressed()
                env.set_opponent_action(1 if keys[pygame.K_UP] else 2 if keys[pygame.K_DOWN] else 0)
        if done:
            break

        # Mejor acción (sin exploración) + valor del crítico
        action, _ = model.predict(obs, deterministic=True)
        ca = float(np.asarray(action).reshape(-1)[0])
        env.dash_action.append(ca)
        env.dash_critic.append(critic_q(model, obs, action))

        # Cómo actúa la policy AHORA: Q por acción y ley de control (acción vs pelota_Y)
        try:
            q = q_over_actions(model, obs)
            grid = np.linspace(-1, 1, len(q))
            env.dash_q = {"vals": q, "chosen": int(np.argmin(np.abs(grid - ca)))}
        except Exception:
            pass
        try:
            pol = policy_over_bally(model, obs)
            grid = np.linspace(-1, 1, len(pol))
            env.dash_pol = {"vals": pol, "cur": int(np.argmin(np.abs(grid - float(obs[1]))))}
        except Exception:
            pass

        obs, r, term, trunc, info = env.step(action)
        if term or trunc:
            obs, _ = env.reset()

        n += 1
        if args.steps and n >= args.steps:
            done = True

    if args.steps:
        print(f"SMOKE OK: {n} decisiones | puntos en gráficos: "
              f"accion={len(env.dash_action)} critico={len(env.dash_critic)}")
    env.close()
    pygame.quit()


if __name__ == "__main__":
    main()
