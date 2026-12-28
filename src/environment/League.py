from pathlib import Path
from typing import Dict
import os

import torch

from brains.NeuralBrain import NeuralBrain
from environment.HaxballEnv import HaxEnv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_epoch_models(phase: int, epoch: int, env: HaxEnv) -> list:
    checkpoints_path = PROJECT_ROOT / "checkpoints" / f"phase_{phase}" / f"epoch_{epoch}"
    models = {}
    for slot in range(6):
        actor_path = checkpoints_path / f"model{epoch}_{slot}.pt"
        critic_path = checkpoints_path / f"model{epoch}_critic_{slot}.pt"
        models[slot] = NeuralBrain(
            bot_body_index=slot % 3,
            team_name="blue" if slot < 3 else "red",
            hax_env=env,
            model_path=str(actor_path),
            critic_path=str(critic_path),
        )
    
    return models

def zero_weights(model: NeuralBrain):
    with torch.no_grad():
        model.model.fc1.weight[:, 13:] = 0.0
        model.critic.fc1.weight[:, 13:] = 0.0

def save_models_to_path(phase: str, models: Dict[int, NeuralBrain]):
    folder_path = PROJECT_ROOT / "checkpoints" / f"phase_{phase}"
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

    for slot, model in models.items():
        actor_path = folder_path / f"model_{slot}.pt"
        critic_path = folder_path / f"model_critic_{slot}.pt"
        torch.save(model.model.state_dict(), actor_path)
        torch.save(model.critic.state_dict(), critic_path)

if __name__ == "__main__":
    env = HaxEnv(action_repeat=10, config=None, render_mode=None)
    starting_models = get_epoch_models(phase=1, epoch=750, env=env)
    for slot, model in starting_models.items():
        print(f"Slot {slot}: Model loaded for team {model.team_name}, bot index {model.bot_body_index}")
    for slot, model in starting_models.items():
        zero_weights(model)
        print(f"Slot {slot}: Weights zeroed for team {model.team_name}, bot index {model.bot_body_index}")
    save_models_to_path(phase="2", models=starting_models)