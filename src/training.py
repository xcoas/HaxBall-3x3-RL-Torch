from pathlib import Path

from environment.HaxballEnv import HaxEnv
from brains.NeuralBrain import NeuralBrain
from brains.BrainWithGoalie import BrainWithGoalie
from environment.HexTrainer import HexTrainer
import torch
import torch.nn as nn
from torch.optim import Adam
from HaxDataclass import HaxTrainConfig
from helpers import initiate_brains_lists

training_phase = input("Enter training phase (1 or 2): ")
teams = ["blue", "red"]
team_indexes = [0, 1, 2]

# training phase 1 train 1 bot at a time 1vs0
if training_phase == "1":
    for team in teams:
        for index in team_indexes:
            blue_bots_modes = ["off", "off", "off"]
            red_bots_modes = ["off", "off", "off"]

            if team == "blue":
                blue_bots_modes[index] = "ppo"
            elif team == "red":
                red_bots_modes[index] = "ppo"
            config = HaxTrainConfig(
                bots_modes={
                    "blue": blue_bots_modes,
                    "red": red_bots_modes,
                },
                trainable_slots=[(team, index)],
                init_mode="scratch",
                ckpt_dir=None,
                reset_critic=True,
                lr_actor=3e-4,
                lr_critic=1e-3,
                random_positions=True,
                random_positions_spread=0.4,  # Spread factor for random positions (0.0 to 1.0)
            )

            env = HaxEnv(action_repeat=10, config=config, render_mode=None)

            blue_brains, red_brains = initiate_brains_lists(config, env)
            models = [brain for brain in blue_brains + red_brains if isinstance(brain, NeuralBrain)]

            loss_fn = nn.MSELoss()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            for model in models:
                model.model.to(device)
                if getattr(model, "critic", None) is not None:
                    model.critic.to(device)

            optimizers = [Adam(model.model.parameters(), lr=config.lr_actor) for model in models]
            critic_optimizers = [Adam(model.critic.parameters(), lr=config.lr_critic) for model in models]

            trainer = HexTrainer(
                models=models, 
                optimizers=optimizers, 
                loss_fn=loss_fn, 
                device=device, 
                environment=env,
                critic_optimizers=critic_optimizers,
                rollout_steps=4096,
                batch_size=256,
                config=config
            )

            epsilons = [model.epsilon for model in models]

            trainer.train(epochs=750, epsilons=epsilons, phase=1)

# training phase 2 all bots train 1vs1
elif training_phase == "2":
    selected_epoch = input("Enter the epoch name to load models from (e.g., 'epoch_10'): ")
    epoch_name = Path(selected_epoch).name

    for index in team_indexes:
        blue_bots_modes = ["off", "off", "off"]
        red_bots_modes = ["off", "off", "off"]

        blue_bots_modes[index] = "ppo"
        red_bots_modes[index] = "ppo"

        config = HaxTrainConfig(
            bots_modes={
                "blue": blue_bots_modes,
                "red": red_bots_modes,
            },
            trainable_slots=[('blue', index), ('red', index)],
            init_mode="finetune",
            ckpt_dir=epoch_name,
            reset_critic=True,
            lr_actor=3e-4,
            lr_critic=1e-3,
            random_positions=True,
            random_positions_spread=0.4,  # Spread factor for random positions (0.0 to 1.0)
        )

        env = HaxEnv(action_repeat=10, config=config, render_mode=None)
        env.approach_scale = 0.1

        blue_brains, red_brains = initiate_brains_lists(config, env)
        models = [brain for brain in blue_brains + red_brains if isinstance(brain, NeuralBrain)]

        for model in models:
            model.epsilon = 0.3
            model.min_epsilon = 0.1
            model.epsilon_decay = 0.997

        loss_fn = nn.MSELoss()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        for model in models:
            model.model.to(device)
            if getattr(model, "critic", None) is not None:
                model.critic.to(device)

        optimizers = [Adam(model.model.parameters(), lr=config.lr_actor) for model in models]
        critic_optimizers = [Adam(model.critic.parameters(), lr=config.lr_critic) for model in models]

        trainer = HexTrainer(
            models=models, 
            optimizers=optimizers, 
            loss_fn=loss_fn, 
            device=device, 
            environment=env,
            critic_optimizers=critic_optimizers,
            rollout_steps=4096,
            batch_size=256,
            config=config
        )

        epsilons = [model.epsilon for model in models]

        trainer.train(epochs=750, epsilons=epsilons, phase=2)
