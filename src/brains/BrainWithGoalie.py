import math
import numpy as np

class BrainWithGoalie:
    def __init__(self, bot_body_index, team_name, hax_env):
        self.env = hax_env
        self.bot_body_index = bot_body_index
        self.team_name = team_name
        self.body = self.env.haxphysics.bodies[self.team_name][self.bot_body_index][0]
        self.ball_body = self.env.haxphysics.bodies['ball']

    def move(self, deadzone=0.0, noise=0.05):
        x1, y1 = self.body.position
        x2, y2 = self.ball_body.position

        if self.bot_body_index == 0 or self.bot_body_index == 1:
            # For the first player, move towards the ball with some noise
            dx = x2 - x1
            dy = y2 - y1
            dist = math.hypot(dx, dy)

            if dist <= deadzone or dist < 1e-6:
                return 0.0, 0.0, 0

            action_x = dx / dist
            action_y = dy / dist

            action_x += np.random.normal(0, noise)
            action_y += np.random.normal(0, noise)

            random = 1 if np.random.uniform(0, 1) < 0.05 else 0

            return action_x, action_y, random
        
        elif self.bot_body_index == 2:
            # For the last player, sit on the goal line and move up and down with some noise
            if self.team_name == 'red':
                goal_line_x = self.env.haxphysics.haxenv.game_width - self.env.haxphysics.haxenv.goal_offset - 40
            else:
                goal_line_x = self.env.haxphysics.haxenv.goal_offset + 40

            goal_line_y = self.env.haxphysics.haxenv.game_height / 2

            action_x = goal_line_x - x1  # Move towards the goal line
            action_y = goal_line_y - y1 + np.random.normal(0, noise)  # Move towards the center of the goal line  

            dx_ball = x2 - x1
            dy_ball = y2 - y1
            dist_ball = math.hypot(dx_ball, dy_ball)

            if dist_ball < self.env.haxphysics.haxenv.player_radius + self.env.haxphysics.haxenv.ball_radius + 10:
                random = 1  # Kick if close to the ball
            else:
                random = 0

            return action_x, action_y, random