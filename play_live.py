"""
play_live.py — Jugá contra el agente SAC MIENTRAS entrena con TUS partidas, y mirá
en vivo cómo toma decisiones el ACTOR.

- Vos controlás la paleta IZQUIERDA con las flechas ↑/↓.
- El agente (paleta DERECHA) entrena en tiempo real SOLO con los datos de la partida
  contra vos (no hay self-play en paralelo). Aprende lento a propósito: la idea es
  VER el proceso de entrenamiento y la toma de decisiones, no que mejore rapidísimo.

HUD — panel del ACTOR (barra a la derecha), que es lo que de verdad querés ver:
  - banda gris  = exploración (σ): el rango de acciones que el actor está probando.
  - marca cian  = intención: la acción que el actor PREFIERE (la media de su política).
  - barra verde = acción APLICADA: la muestra que realmente movió la paleta.
Y unas líneas de texto con: dirección/magnitud de la decisión, σ, el valor del crítico
(qué tan bien cree que va) y el progreso del entrenamiento (updates y experiencias).

Controles: ↑/↓ mover tu paleta | ESC o cerrar ventana: salir (guarda lo aprendido).

Uso:
    python play_live.py
    python play_live.py --grad-steps 4    # entrena más por frame (menos fluido)
"""

import argparse
import numpy as np
import pygame
import gymnasium as gym
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from pong_env import PongEnv


def _dir_label(v: float) -> str:
    """Texto de dirección a partir de un valor de acción en [-1, 1]."""
    if v > 0.05:
        return f"BAJAR {abs(v):.2f}"
    if v < -0.05:
        return f"SUBIR {abs(v):.2f}"
    return "QUIETO"


class LiveHumanWrapper(gym.Wrapper):
    """
    Modo en vivo: lee el teclado del humano (paleta IZQUIERDA) en cada decisión y
    procesa los eventos de Pygame (cerrar / ESC). El agente (derecha) lo controla SB3.
    """

    def __init__(self, env: PongEnv):
        super().__init__(env)
        self.quit = False

    def step(self, action):
        if pygame.display.get_init():
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.quit = True
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    self.quit = True
            keys = pygame.key.get_pressed()
            if keys[pygame.K_UP]:
                opp = 1
            elif keys[pygame.K_DOWN]:
                opp = 2
            else:
                opp = 0
            self.env.set_opponent_action(opp)

        # Guardar la acción APLICADA (la muestra que SB3 mandó) para el HUD
        self.env._last_agent_action = action
        return self.env.step(action)


class LiveHudCallback(BaseCallback):
    """
    En cada decisión: lee qué decidió el ACTOR (media + σ), la acción aplicada y el
    valor del crítico, y actualiza el HUD. NO inyecta datos: el agente entrena solo
    con las transiciones de tu partida que SB3 recolecta al hacer learn().
    """

    def __init__(self, pong: PongEnv, wrapper: LiveHumanWrapper, verbose: int = 0):
        super().__init__(verbose)
        self.pong = pong
        self.wrapper = wrapper

    def _actor_decision(self):
        """Devuelve (mean, std) de la política del actor para el estado actual."""
        try:
            obs = self.pong._get_obs()
            obs_t = self.model.policy.obs_to_tensor(obs)[0]
            with torch.no_grad():
                mean_actions, log_std, _ = self.model.actor.get_action_dist_params(obs_t)
                mean = float(torch.tanh(mean_actions).reshape(-1)[0].item())  # acción preferida
                std = float(torch.exp(log_std).reshape(-1).mean().item())      # exploración
            return mean, std
        except Exception:
            return None, None

    def _critic_value(self):
        """Valor Q del crítico para el estado-acción actual."""
        try:
            obs = self.pong._get_obs()
            act = self.pong._last_agent_action
            if act is None:
                return None
            obs_t = self.model.policy.obs_to_tensor(obs)[0]
            act_t = torch.as_tensor(np.asarray(act).reshape(1, -1)).float().to(self.model.device)
            with torch.no_grad():
                qs = self.model.critic(obs_t, act_t)
                return float(torch.min(torch.cat(list(qs), dim=1)).item())
        except Exception:
            return None

    def _on_step(self) -> bool:
        applied = float(np.asarray(self.pong._last_agent_action).reshape(-1)[0]) \
            if self.pong._last_agent_action is not None else 0.0
        mean, std = self._actor_decision()
        val = self._critic_value()

        # Datos para la barra del actor
        self.pong.hud_action = {
            "applied": applied,
            "mean": mean if mean is not None else applied,
            "std": std if std is not None else 0.0,
        }

        info0 = self.locals.get("infos", [{}])[0]
        training = self.model.replay_buffer.size() >= self.model.learning_starts
        self.pong.hud_lines = [
            "ACTOR — toma de decisiones en vivo",
            f"intencion (media): {_dir_label(mean) if mean is not None else '--'}",
            f"aplicada (muestra): {_dir_label(applied)}",
            f"exploracion σ: {std:.2f}" if std is not None else "exploracion σ: --",
            f"critico Q≈{val:+.2f} (que tan bien cree que va)" if val is not None else "",
            f"{'ENTRENANDO' if training else 'juntando datos...'}  "
            f"updates: {self.model._n_updates}  experiencias: {self.model.replay_buffer.size()}",
            f"marcador   vos {info0.get('opponent_score', 0)} - {info0.get('agent_score', 0)} agente",
        ]
        return not self.wrapper.quit


def main():
    parser = argparse.ArgumentParser(
        description="Jugar contra el agente SAC mientras entrena con tus partidas (con HUD del actor)"
    )
    parser.add_argument("--model-path", type=str, default="models/sac_pong.zip",
                        help="Modelo SAC a cargar y seguir entrenando")
    parser.add_argument("--grad-steps", type=int, default=1,
                        help="Pasos de gradiente por decisión (más = aprende más rápido, menos fluido)")
    parser.add_argument("--save", action="store_true",
                        help="Guardar lo aprendido en vivo en un archivo SEPARADO "
                             "(models/sac_pong_live.zip); NUNCA pisa el modelo principal")
    parser.add_argument("--selftest", type=int, default=0,
                        help="(debug) corre N pasos SIN ventana para verificar la lógica y sale")
    args = parser.parse_args()

    print(f"Cargando modelo desde: {args.model_path}")
    model = SAC.load(args.model_path)
    model.learning_starts = 200          # empezar a entrenar enseguida
    model.gradient_steps = max(1, args.grad_steps)

    headless = args.selftest > 0
    render_mode = None if headless else "human"

    pong = PongEnv(render_mode=render_mode)
    pong.handle_render_events = False     # los eventos los maneja el wrapper
    wrapped = LiveHumanWrapper(pong)
    model.set_env(wrapped)

    callback = LiveHudCallback(pong, wrapped)

    if not headless:
        print("\n=== JUGÁ Y MIRALO DECIDIR / APRENDER ===")
        print("Tu paleta: IZQUIERDA con ↑/↓")
        print("El agente (DERECHA) entrena en vivo SOLO con esta partida.")
        print("Mirá el panel del ACTOR a la derecha: intención (cian), aplicada (verde), σ (gris).")
        print("ESC o cerrar ventana para salir (guarda lo aprendido).\n")

    total = args.selftest if headless else 10_000_000
    model.learn(total_timesteps=total, callback=callback,
                reset_num_timesteps=False, progress_bar=False)

    if args.save:
        live_path = "models/sac_pong_live.zip"
        model.save(live_path)
        print(f"Modelo en vivo guardado en: {live_path} (el modelo principal NO se tocó)")
    else:
        print("No se guardó nada (para no degradar el modelo principal).")
        print("Si querés conservar lo aprendido en vivo, usá --save (lo guarda aparte).")

    pong.close()
    if headless:
        print(f"SELFTEST OK: {total} pasos | updates={model._n_updates} "
              f"| experiencias={model.replay_buffer.size()}")


if __name__ == "__main__":
    main()
