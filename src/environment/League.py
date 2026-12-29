from pathlib import Path
from typing import Dict
import os
import random
import torch

from HaxDataclass import HaxTrainConfig
from brains.NeuralBrain import NeuralBrain
from environment.HaxballEnv import HaxEnv
from environment.HexTrainer import HexTrainer

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_epoch_models(phase: int, epoch: int, env: HaxEnv) -> Dict[int, NeuralBrain]:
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

def get_slot_model(phase: int, epoch: int, slot: int, env: HaxEnv) -> NeuralBrain:
    checkpoints_path = PROJECT_ROOT / "checkpoints" / f"phase_{phase}" / f"epoch_{epoch}"
    actor_path = checkpoints_path / f"model{epoch}_{slot}.pt"
    critic_path = checkpoints_path / f"model{epoch}_critic_{slot}.pt"
    model = NeuralBrain(
        bot_body_index=slot % 3,
        team_name="blue" if slot < 3 else "red",
        hax_env=env,
        model_path=str(actor_path),
        critic_path=str(critic_path),
    )
    
    return model

def zero_weights(model: NeuralBrain):
    with torch.no_grad():
        model.model.fc1.weight[:, 13:] = 0.0
        model.critic.fc1.weight[:, 13:] = 0.0

def save_models_to_path(phase: int, models: Dict[int, NeuralBrain], epoch: int = 0):
    folder_path = PROJECT_ROOT / "checkpoints" / f"phase_{phase}"
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

    epoch_folder_path = folder_path / f"epoch_{epoch}"
    if not os.path.exists(epoch_folder_path):
        os.makedirs(epoch_folder_path)

    for slot, model in models.items():
        actor_path = epoch_folder_path / f"model{epoch}_{slot}.pt"
        critic_path = epoch_folder_path / f"model{epoch}_critic_{slot}.pt"
        torch.save(model.model.state_dict(), actor_path)
        torch.save(model.critic.state_dict(), critic_path)

def choose_opponent_model(
        team_name: str, 
        historical_percent: float, 
        env: HaxEnv,
    ) -> NeuralBrain:
    slot = random.choice([3, 4, 5] if team_name == "blue" else [0, 1, 2])
    base = PROJECT_ROOT / "checkpoints" / "phase_2"

    epochs = []
    for folder in base.glob("epoch_*"):
        epoch = int(folder.name.split("_")[1])
        if (folder / f"model{epoch}_{slot}.pt").exists():
            epochs.append(epoch)
    epochs.sort()

    if len(epochs) > 1 and random.random() < historical_percent:
        chosen = random.choice(epochs[:-1])
    else:
        chosen = epochs[-1]

    return get_slot_model(phase=2, epoch=chosen, slot=slot, env=env)

def get_learning_model(slot: int, env: HaxEnv) -> NeuralBrain:
    base = PROJECT_ROOT / "checkpoints" / "phase_2"

    epochs = []
    for folder in base.glob("epoch_*"):
        epoch = int(folder.name.split("_")[1])
        if (folder / f"model{epoch}_{slot}.pt").exists():
            epochs.append(epoch)

    return get_slot_model(phase=2, epoch=max(epochs), slot=slot, env=env)

def get_latest_epoch(slot: int) -> int:
    base = PROJECT_ROOT / "checkpoints" / "phase_2"
    return max(
        int(folder.name.split("_")[1])
        for folder in base.glob("epoch_*")
        if (folder / f"model{folder.name.split('_')[1]}_{slot}.pt").exists()
    )

def compute_league_eps(
        training_round: int,
        total_rounds: int,
        epoch_in_block: int,
        epochs_per_block: int,
        stall_boost: float = 0.0,
) -> float:
    progress = training_round / max(1, total_rounds - 1)
    base = 0.22 * (1.0 - progress) + 0.04 * progress

    within = epoch_in_block / max(1, epochs_per_block - 1)
    warmup = 0.14 * ((1.0 - within) ** 2)

    eps = base + warmup + stall_boost
    return max(0.03, min(0.40, eps))

def run_league_phase_2():
    training_rounds = 50
    training_order = [0, 3, 1, 4, 2, 5]
    epochs_per_model = 10

    slot_stall_boost = {
        s: 0.0 for s in training_order
    }

    config = HaxTrainConfig(
        bots_modes={
            "blue": ["ppo", "off", "off"],
            "red": ["ppo", "off", "off"],
        },
        trainable_slots=[('blue', 0)],
        init_mode="scratch",
        ckpt_dir=None,
        reset_critic=True,
        lr_actor=3e-4,
        lr_critic=1e-3,
        random_positions=True,
        random_positions_spread=0.4,  # Spread factor for random positions (0.0 to 1.0)
    )

    env = HaxEnv(action_repeat=10, config=config, render_mode=None)
    env.approach_scale = 0.1
    
    starting_models = get_epoch_models(phase=1, epoch=750, env=env)
    for model in starting_models.values():
        zero_weights(model)
    save_models_to_path(phase=2, models=starting_models, epoch=0)

    for training_round in range(training_rounds):
        for current_slot in training_order:
            latest = get_latest_epoch(current_slot)
            learner = get_learning_model(current_slot, env)
            team = learner.team_name
            opponent = choose_opponent_model(team, historical_percent=0.5, env=env)
            learner.bot_body_index = 0
            opponent.bot_body_index = 0
            config.trainable_slots = [(team, 0)]

            models = [learner, opponent]
            trainer = HexTrainer(
                models=models,
                optimizers=[torch.optim.Adam(m.model.parameters(), lr=config.lr_actor) for m in models],
                critic_optimizers=[torch.optim.Adam(m.critic.parameters(), lr=config.lr_critic) for m in models],
                loss_fn=torch.nn.MSELoss(),
                device=torch.device("cpu"),
                environment=env,
                config=config,
            )
            prev_blue, prev_red = env.blue_score, env.red_score
            trainer.prev_blue, trainer.prev_red = prev_blue, prev_red

            for epoch in range(epochs_per_model):
                if epoch > 0:
                    new_opponent = choose_opponent_model(team, historical_percent=0.5, env=env)
                    opponent.model.load_state_dict(new_opponent.model.state_dict())
                    trainer.reset_episode()

                eps_learner = compute_league_eps(
                    training_round = training_round,
                    total_rounds = training_rounds,
                    epoch_in_block = epoch,
                    epochs_per_block = epochs_per_model,
                    stall_boost = slot_stall_boost[current_slot],
                )
                eps_opp = max(0.02, min(eps_learner * 0.6, 0.18))

                trainer.train_epoch([eps_learner, eps_opp])

            goals_for = (env.blue_score - prev_blue) if team == "blue" else (env.red_score - prev_red)
            goals_against = (env.red_score - prev_red) if team == "blue" else (env.blue_score - prev_blue)
            goal_diff = goals_for - goals_against

            if goals_for == 0 or goal_diff <= -15:
                slot_stall_boost[current_slot] = min(0.16, slot_stall_boost[current_slot] + 0.06)
            elif goal_diff <= -5:
                slot_stall_boost[current_slot] = min(0.16, slot_stall_boost[current_slot] + 0.03)
            elif goal_diff >= 5:
                slot_stall_boost[current_slot] = max(0.0, slot_stall_boost[current_slot] - 0.05)
            else:
                slot_stall_boost[current_slot] = max(0.0, slot_stall_boost[current_slot] - 0.02)

            save_models_to_path(phase=2, models={current_slot: learner}, epoch=latest + epochs_per_model)

            print(
                f"saved slot {current_slot} -> epoch_{latest + epochs_per_model} | "
                f"goals_for={goals_for} | goals_against={goals_against} | goal_diff={goal_diff} | "
                f"last_eps={eps_learner:.3f} | "
                f"stall_boost={slot_stall_boost[current_slot]:.2f}"
            )