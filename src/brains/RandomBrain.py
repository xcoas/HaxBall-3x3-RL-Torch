import math
import numpy as np

class RandomBrain:
    def __init__(self, bot_body_index, team_name, hax_env, bot_action_repeat=5):
        self.env = hax_env
        self.bot_body_index = bot_body_index
        self.team_name = team_name
        self.body = self.env.haxphysics.bodies[self.team_name][self.bot_body_index][0]
        self.ball_body = self.env.haxphysics.bodies['ball']
        self.action_repeat = self.bot_action_repeat = bot_action_repeat
        self.current_action_repeat = 0
        self.last_move = None
        self.bounds = [
            self.env.haxphysics.haxenv.goal_offset + 40,
            self.env.haxphysics.haxenv.game_width - self.env.haxphysics.haxenv.goal_offset - 40,
            self.env.haxphysics.haxenv.goal_offset + 40,
            self.env.haxphysics.haxenv.game_height - self.env.haxphysics.haxenv.goal_offset - 40
        ]

    @staticmethod
    def wall_pressure(pos: float, min_boud: float, max_bound: float, margin=50) -> float:
        dist_min = pos - min_boud
        dist_max = max_bound - pos

        push = 0.0
        if dist_min < margin:
            push += (margin - dist_min) / margin
        if dist_max < margin:
            push -= (margin - dist_max) / margin

        return max(-1.0, min(1.0, push))

    def move(self, deadzone=0.0, noise=0.05, bias_strength=20.5):
        if self.current_action_repeat < self.action_repeat and self.last_move is not None:
            self.current_action_repeat += 1
            return self.last_move
        self.current_action_repeat = 0
        self.last_move = None
        x_min, x_max, y_min, y_max = self.bounds

        bx = self.wall_pressure(self.body.position.x, x_min, x_max)
        by = self.wall_pressure(self.body.position.y, y_min, y_max)

        action_x = float(np.random.normal(0.0, noise)) + bx * bias_strength
        action_y = float(np.random.normal(0.0, noise)) + by * bias_strength

        action_x = max(-1.0, min(1.0, action_x))
        action_y = max(-1.0, min(1.0, action_y))
        kick = 1 if np.random.uniform(0, 1) < 0.15 else 0

        self.last_move = (action_x, action_y, kick)
        return action_x, action_y, kick