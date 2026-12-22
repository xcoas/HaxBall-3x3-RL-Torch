import random

from environment.HaxballEnv import HaxEnv
from brains.MoveAtBallBrain import MoveAtBallBrain
from brains.BrainWithGoalie import BrainWithGoalie
from brains.RandomBrain import RandomBrain
from brains.NeuralBrain import NeuralBrain
import pygame as pg

haxenv = HaxEnv(render_mode="human", action_repeat=1)
move_at_ball_brains = [
    MoveAtBallBrain(bot_body_index=i, team_name='blue', hax_env=haxenv) for i in range(3)
]
goalie_brains = [
    BrainWithGoalie(bot_body_index=i, team_name='red', hax_env=haxenv) for i in range(3)
]
random_brains = [
    RandomBrain(bot_body_index=i, team_name='red', hax_env=haxenv, bot_action_repeat=10) for i in range(3)
]
neural_brains = [
    NeuralBrain(bot_body_index=i, team_name='blue', hax_env=haxenv) for i in range(3)
]

running = True
while running:
    for event in pg.event.get():
        if event.type == pg.QUIT:
            running = False
    action = []
    for brain in neural_brains:
        action_x, action_y, kick = brain.move(deadzone=0.0, noise=0.0)
        action.append((action_x, action_y, kick))
    for brain in random_brains:
        action_x, action_y, kick = brain.move(deadzone=0.0, noise=100.0, bias_strength=20.5)
        action.append((action_x, action_y, kick))
    blue_obs, red_obs, reward, terminated, truncated, info = haxenv.step(action)

    if terminated or truncated:
        haxenv.reset()