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

        blue_obs = [self.get_observation('blue', i) for i in range(3)]
        red_obs = [self.get_observation('red', i) for i in range(3)]

        blue_rewards = [0, 0, 0]

        if self.haxphysics.bodies['ball'].position[0] < self.goal_offset:
            blue_rewards = [-1, -1, -1]
            self.red_score += 1
            return blue_obs, red_obs, blue_rewards, True, False, {}  # Red scores
        elif self.haxphysics.bodies['ball'].position[0] > self.game_width - self.goal_offset:
            blue_rewards = [1, 1, 1]
            self.blue_score += 1
            return blue_obs, red_obs, blue_rewards, True, False, {}  # Blue scores
        else:
            self.current_game_len += 1
            if self.current_game_len >= self.max_game_len:
                return blue_obs, red_obs, blue_rewards, False, True, {}  # Game over Timeout
            return blue_obs, red_obs, blue_rewards, False, False, {}  # No score yet

    def normalize_by_width(self, value):
        return value / self.game_width

    def normalize_by_height(self, value):
        return value / self.game_height

    def get_observation(self, team_name=None, player_index=None):
        player_body = self.haxphysics.bodies[team_name][player_index][0] if team_name and player_index is not None else None
        ball_body = self.haxphysics.bodies['ball']
        if player_body is None or ball_body is None:
            return None  # Return None if player or ball body is not found

        observation = [
            self.normalize_by_width(ball_body.position[0]) - self.normalize_by_width(player_body.position[0]),
            self.normalize_by_height(ball_body.position[1]) - self.normalize_by_height(player_body.position[1]),
            self.normalize_by_width(ball_body.velocity[0]),
            self.normalize_by_height(ball_body.velocity[1]),
        ]
        
        return observation