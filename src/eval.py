import random

from environment.HaxballEnv import HaxEnv
import pygame as pg

haxenv = HaxEnv(render_mode="human", action_repeat=1, play_as=None)

running = True
while running:
    for event in pg.event.get():
        if event.type == pg.QUIT:
            running = False
    action = []
    for _ in range(6):
        action.append((random.uniform(-1, 1), random.uniform(-1, 1), random.randint(0, 1)))
    observation, reward, terminated, truncated, info = haxenv.step(action)

    if terminated or truncated:
        haxenv.reset()