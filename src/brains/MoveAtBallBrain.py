import math
import numpy as np

class MoveAtBallBrain:
    def __init__(self, bot_body_index, team_name, hax_env):
        self.env = hax_env
        self.bot_body_index = bot_body_index
        self.team_name = team_name
        self.body = self.env.haxphysics.bodies[self.team_name][self.bot_body_index][0]
        self.ball_body = self.env.haxphysics.bodies['ball']

    def move(self, deadzone=0.0, noise=0.05):
        x1, y1 = self.body.position
        x2, y2 = self.ball_body.position
        dx = x2 - x1
        dy = y2 - y1
        dist = math.hypot(dx, dy)

        if dist <= deadzone or dist < 1e-6:
            return 0.0, 0.0

        action_x = dx / dist
        action_y = dy / dist

        action_x += np.random.normal(0, noise)
        action_y += np.random.normal(0, noise)

        random = 1 if np.random.uniform(0, 1) < 0.05 else 0

        return action_x, action_y, random