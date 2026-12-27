from HaxDataclass import HaxTrainConfig
from environment.HaxballEnv import HaxEnv
from brains.MoveAtBallBrain import MoveAtBallBrain
from brains.NeuralBrain import NeuralBrain
from brains.BrainWithGoalie import BrainWithGoalie
from brains.RandomBrain import RandomBrain

def initiate_brains_lists(config: HaxTrainConfig, env: HaxEnv, model_paths=None, critic_paths=None):
    blue_brains = []
    red_brains = []
    if model_paths is None or critic_paths is None:
        for team, modes in config.bots_modes.items():
            for i, mode in enumerate(modes):
                if mode == "ppo":
                    brain = NeuralBrain(bot_body_index=i, team_name=team, hax_env=env)
                elif mode == "goalie":
                    brain = BrainWithGoalie(bot_body_index=i, team_name=team, hax_env=env)
                else:
                    continue  # Skip other modes for now
                if team == "blue":
                    blue_brains.append(brain)
                else:
                    red_brains.append(brain)
    else:
        for team, modes in config.bots_modes.items():
            for i, mode in enumerate(modes):
                if mode == "ppo":
                    model_path = model_paths[team][i] if model_paths else None
                    critic_path = critic_paths[team][i] if critic_paths else None
                    brain = NeuralBrain(bot_body_index=i, team_name=team, hax_env=env,
                                        model_path=model_path, critic_path=critic_path)
                elif mode == "goalie":
                    brain = BrainWithGoalie(bot_body_index=i, team_name=team, hax_env=env)
                else:
                    continue  # Skip other modes for now
                if team == "blue":
                    blue_brains.append(brain)
                else:
                    red_brains.append(brain)

    return blue_brains, red_brains

def get_brains_list(type: str, opponent_side: str, haxenv: HaxEnv, num_players: int = 3):
    if type == 'random':
        return [RandomBrain(bot_body_index=i, team_name=opponent_side, hax_env=haxenv) for i in range(num_players)]
    if type == 'move_at_ball':
        return [MoveAtBallBrain(bot_body_index=i, team_name=opponent_side, hax_env=haxenv) for i in range(num_players)]
    if type == 'goalie':
        return [BrainWithGoalie(bot_body_index=i, team_name=opponent_side, hax_env=haxenv) for i in range(num_players)]
    if type == 'neural':
        return [NeuralBrain(bot_body_index=i, team_name=opponent_side, hax_env=haxenv) for i in range(num_players)]