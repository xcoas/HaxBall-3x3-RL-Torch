from environment.Renderer import HaxRenderer
from environment.Physics import HaxPhysics
import pygame as pg

class HaxEnv():
    def __init__(self, render_mode=None, action_repeat=1, play_as=None):
        self.game_width, self.game_height = 1200, 800
        self.action_repeat = action_repeat
        self.play_as = play_as
        self.goal_offset = 100
        self.goal_width = 250
        self.goal_center = self.game_height / 2
        self.red_score, self.blue_score = 0, 0
        self.max_game_len = 5000
        self.current_game_len = 0

        self.walls = [
            ((self.goal_offset, 0), (self.game_width - self.goal_offset, 0)),
            ((self.goal_offset, self.game_height), (self.game_width - self.goal_offset, self.game_height)),
            ((self.goal_offset, 0), (self.goal_offset, self.goal_center - self.goal_width / 2)),
            ((self.goal_offset, self.goal_center + self.goal_width / 2), (self.goal_offset, self.game_height)),
            ((self.game_width - self.goal_offset, 0), (self.game_width - self.goal_offset, self.goal_center - self.goal_width / 2)),
            ((self.game_width - self.goal_offset, self.goal_center + self.goal_width / 2), (self.game_width - self.goal_offset, self.game_height)),
            ((0, self.goal_center - self.goal_width / 2), (0, self.goal_center + self.goal_width / 2)),
            ((self.game_width, self.goal_center - self.goal_width / 2), (self.game_width, self.goal_center + self.goal_width / 2)),
            ((self.game_width, self.goal_center - self.goal_width / 2), (self.game_width - self.goal_offset, self.goal_center - self.goal_width / 2)),
            ((self.game_width, self.goal_center + self.goal_width / 2), (self.game_width - self.goal_offset, self.goal_center + self.goal_width / 2)),
            ((0, self.goal_center - self.goal_width / 2), (self.goal_offset, self.goal_center - self.goal_width / 2)),
            ((0, self.goal_center + self.goal_width / 2), (self.goal_offset, self.goal_center + self.goal_width / 2))
        ]

        self.ball_radius, self.player_radius = 10, 20
        self.players_positions = {
            'blue': [(self.game_width//2*0.75, self.game_height//2), (self.game_width//2*0.75, self.game_height//2 - 100), (self.game_width//2*0.75, self.game_height//2 + 100)],
            'red': [(self.game_width//2*1.25, self.game_height//2), (self.game_width//2*1.25, self.game_height//2 - 100), (self.game_width//2*1.25, self.game_height//2 + 100)]
        }
        self.ball_position = (self.game_width//2, self.game_height//2)

        self.render_mode = render_mode
        self.haxphysics = HaxPhysics(self)
        if self.render_mode == 'human':
            self.haxrenderer = HaxRenderer(self.game_width, self.game_height, self.haxphysics)

    def reset(self):
        self.current_game_len = 0
        self.haxphysics.reset()
        return self.get_observation()

    def listen_to_keyboard_input(self):
        keys = pg.key.get_pressed()
        action = [0, 0, 0]  # Default action: no movement, no kick

        if keys[pg.K_UP]:
            action[1] = -1 # Move up
        elif keys[pg.K_DOWN]:
            action[1] = 1  # Move down

        if keys[pg.K_LEFT]:
            action[0] = -1 # Move left
        elif keys[pg.K_RIGHT]:
            action[0] = 1  # Move right

        if keys[pg.K_SPACE]:
            action[2] = 1   # Kick

        return action

    def step(self, actions=None):
        if actions is None:
            actions = [(0, 0, 0)] * 6  # No action for all players

        actions_blue = actions[:3]
        actions_red = actions[3:]

        if self.play_as == 'blue':
            actions_blue[0] = self.listen_to_keyboard_input()
        elif self.play_as == 'red':
            actions_red[0] = self.listen_to_keyboard_input()

        text = f"Blue: {self.blue_score} - Red: {self.red_score}"

        for _ in range(self.action_repeat):
            self.haxphysics.step(1/60.0, actions_blue, actions_red)
            if self.render_mode == "human":
                self.haxrenderer.render(text)

        if self.haxphysics.bodies['ball'].position[0] < self.goal_offset:
            self.red_score += 1
            return 0, 1, True, False, {}  # Red scores
        elif self.haxphysics.bodies['ball'].position[0] > self.game_width - self.goal_offset:
            self.blue_score += 1
            return 1, 0, True, False, {}  # Blue scores
        else:
            self.current_game_len += 1
            if self.current_game_len >= self.max_game_len:
                return 0, 0, False, True, {}  # Game over Timeout
            return 0, 0, False, False, {}  # No score yet

    def get_observation(self):
        return 0