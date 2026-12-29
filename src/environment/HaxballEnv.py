from environment.Renderer import HaxRenderer
from environment.Physics import HaxPhysics
import pygame as pg

class HaxEnv():
    def __init__(self, render_mode=None, action_repeat=1, play_as=None, config=None):
        self.game_width, self.game_height = 1200, 800
        self.action_repeat = action_repeat
        self.play_as = play_as
        self.goal_offset = 100
        self.goal_width = 250
        self.goal_center = self.game_height / 2
        self.red_score, self.blue_score = 0, 0
        self.max_game_len = 1000
        self.current_game_len = 0

        self.approach_scale = 0.5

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
        self.left_side_corners = [
            (self.goal_offset, 0),
            (self.goal_offset, self.game_height),
            (self.game_width//2, 0),
            (self.game_width//2, self.game_height)
        ]
        self.right_side_corners = [
            (self.game_width - self.goal_offset, 0),
            (self.game_width - self.goal_offset, self.game_height),
            (self.game_width//2, 0),
            (self.game_width//2, self.game_height)
        ]

        self.ball_radius, self.player_radius = 15, 30
        self.players_positions = {
            'blue': [(self.game_width//2*0.75, self.game_height//2), (self.game_width//2*0.75, self.game_height//2 - 100), (self.game_width//2*0.75, self.game_height//2 + 100)],
            'red': [(self.game_width//2*1.25, self.game_height//2), (self.game_width//2*1.25, self.game_height//2 - 100), (self.game_width//2*1.25, self.game_height//2 + 100)]
        }
        self.ball_position = (self.game_width//2, self.game_height//2)
        self.config = config

        self.render_mode = render_mode
        self.haxphysics = HaxPhysics(self)
        if self.render_mode == 'human':
            self.haxrenderer = HaxRenderer(self.game_width, self.game_height, self.haxphysics)

    def reset(self):
        self.current_game_len = 0
        self.haxphysics.reset()
        return [self.get_observation('blue', i) for i in range(3)], [self.get_observation('red', i) for i in range(3)], {}

    def listen_to_keyboard_input(self, team=None):
        keys = pg.key.get_pressed()
        action = [0, 0, 0]

        if team == 'blue':
            if keys[pg.K_UP]:
                action[1] = -1
            elif keys[pg.K_DOWN]:
                action[1] = 1

            if keys[pg.K_LEFT]:
                action[0] = -1
            elif keys[pg.K_RIGHT]:
                action[0] = 1

            if keys[pg.K_SPACE]:
                action[2] = 1

        elif team == 'red':
            if keys[pg.K_UP]:
                action[1] = 1
            elif keys[pg.K_DOWN]:
                action[1] = -1

            if keys[pg.K_LEFT]:
                action[0] = 1
            elif keys[pg.K_RIGHT]:
                action[0] = -1

            if keys[pg.K_SPACE]:
                action[2] = 1

        return action

    def step(self, actions=None):
        if actions is None:
            actions = [(0, 0, 0)] * 6

        actions_blue = list(actions[:3])
        actions_red = list(actions[3:])

        if self.play_as == 'blue':
            actions_blue[0] = self.listen_to_keyboard_input(team='blue')
        elif self.play_as == 'red':
            actions_red[0] = self.listen_to_keyboard_input(team='red')

        text = f"Blue: {self.blue_score} - Red: {self.red_score}"
        ball = self.haxphysics.bodies['ball']
        bodies = {team: self.haxphysics.bodies[team] for team in ('blue', 'red')}
        ball_before = (float(ball.position[0]), float(ball.position[1]))
        pos_before = {
            team: {i: (float(s[0].position[0]), float(s[0].position[1]))
                for i, s in enumerate(bodies[team]) if s is not None}
            for team in bodies
        }

        unstuck = False
        for _ in range(self.action_repeat):
            self.haxphysics.step(1/60.0, actions_blue, actions_red)
            unstuck |= self.haxphysics.ball_unstuck_this_step

            self._clamp_ball_to_arena()

            if self.render_mode == "human":
                self.haxrenderer.render(text)

        ball_reward = 0.0 if unstuck else (float(ball.position[0]) - ball_before[0]) / self.game_width

        rewards = [0.0] * 6
        for team, offset, sign in (('blue', 0, 1), ('red', 3, -1)):
            for i, before in pos_before[team].items():
                after = bodies[team][i][0].position
                d0 = ((ball_before[0] - before[0]) ** 2 + (ball_before[1] - before[1]) ** 2) ** 0.5
                d1 = ((ball_before[0] - after[0]) ** 2 + (ball_before[1] - after[1]) ** 2) ** 0.5
                rewards[offset + i] = self.approach_scale * (d0 - d1) / self.game_width + sign * ball_reward

        goal = 0
        if ball.position[0] < self.goal_offset:
            goal = -1
            self.red_score += 1
        elif ball.position[0] > self.game_width - self.goal_offset:
            goal = 1
            self.blue_score += 1

        for i in range(3):
            rewards[i] += goal
            rewards[i + 3] -= goal

        obs = {
            team: [self.get_observation(team, i) if bodies[team][i] is not None else None for i in range(3)]
            for team in bodies
        }
        self.current_game_len += 1
        terminated = goal != 0
        truncated = not terminated and self.current_game_len >= self.max_game_len
        return obs['blue'], obs['red'], rewards, terminated, truncated, {}

    def normalize_by_width(self, value):
        return value / self.game_width

    def normalize_by_height(self, value):
        return value / self.game_height

    def _clamp_ball_to_arena(self):
        ball = self.haxphysics.bodies['ball']
        r = self.ball_radius
        x, y = float(ball.position.x), float(ball.position.y)
        vx, vy = float(ball.velocity.x), float(ball.velocity.y)

        goal_top = self.goal_center - self.goal_width / 2
        goal_bottom = self.goal_center + self.goal_width / 2
        in_goal_y = goal_top < y < goal_bottom

        clamped = False

        if y < r:
            y = r
            vy = abs(vy) * 0.5
            clamped = True
        elif y > self.game_height - r:
            y = self.game_height - r
            vy = -abs(vy) * 0.5
            clamped = True

        if in_goal_y:
            if x < r:
                x = r
                vx = 0.0
                clamped = True
            elif x > self.game_width - r:
                x = self.game_width - r
                vx = 0.0
                clamped = True
        else:
            min_x = self.goal_offset + r
            max_x = self.game_width - self.goal_offset - r
            if x < min_x:
                x = min_x
                vx = abs(vx) * 0.5
                clamped = True
            elif x > max_x:
                x = max_x
                vx = -abs(vx) * 0.5
                clamped = True

        max_v = getattr(self.haxphysics, "max_ball_speed", 1000.0)
        speed = (vx * vx + vy * vy) ** 0.5
        if max_v and speed > max_v:
            scale = max_v / speed
            vx *= scale
            vy *= scale
            clamped = True

        if clamped:
            ball.position = (x, y)
            ball.velocity = (vx, vy)

    def normalize_velocity(self, velocity):
        max_ball_speed = self.haxphysics.max_ball_speed
        return velocity / max_ball_speed if max_ball_speed != 0 else 0

    def get_observation(self, team_name=None, player_index=None):
        if self.config is None:
            return [0.0] * 38
        if self.config.bots_modes[team_name][player_index] == "off":
            return [0.0] * 38

        player_slot = self.haxphysics.bodies[team_name][player_index]
        if player_slot is None:
            return [0.0] * 38
        player_body = player_slot[0]
        ball_body = self.haxphysics.bodies['ball']

        px_raw, py_raw = player_body.position[0], player_body.position[1]
        bx_raw, by_raw = ball_body.position[0], ball_body.position[1]
        pvx_raw, pvy_raw = player_body.velocity[0], player_body.velocity[1]
        bvx_raw, bvy_raw = ball_body.velocity[0], ball_body.velocity[1]

        if team_name == 'red':
            px_raw = self.game_width - px_raw
            bx_raw = self.game_width - bx_raw
            pvx_raw = -pvx_raw
            bvx_raw = -bvx_raw

        px = self.normalize_by_width(px_raw)
        py = self.normalize_by_height(py_raw)
        bx = self.normalize_by_width(bx_raw)
        by = self.normalize_by_height(by_raw)

        pvx = self.normalize_velocity(pvx_raw)
        pvy = self.normalize_velocity(pvy_raw)
        bvx = self.normalize_velocity(bvx_raw)
        bvy = self.normalize_velocity(bvy_raw)

        opp_goal_x = self.normalize_by_width(self.game_width - self.goal_offset)
        team_goal_x = self.normalize_by_width(self.goal_offset)
        goal_y = self.normalize_by_height(self.goal_center)

        player_to_ball = (bx - px, by - py)
        ball_to_opponent_goal = (opp_goal_x - bx, goal_y - by)
        ball_to_team_goal = (team_goal_x - bx, goal_y - by)
        player_to_opponent_goal = (opp_goal_x - px, goal_y - py)

        return [
            player_to_ball[0],
            player_to_ball[1],
            bvx,
            bvy,
            pvx,
            pvy,
            ball_to_opponent_goal[0],
            ball_to_opponent_goal[1],
            ball_to_team_goal[0],
            ball_to_team_goal[1],
            player_to_opponent_goal[0],
            player_to_opponent_goal[1],
        ] + self.extra_observation(team_name, player_index)

    def extra_observation(self, team, index):
        me = self.haxphysics.bodies[team][index][0]
        ball = self.haxphysics.bodies['ball']
        sign = -1.0 if team == 'red' else 1.0
        reach = self.player_radius + self.ball_radius + 5
        features = [float(me.position.get_distance(ball.position) < reach)]

        enemy = 'blue' if team == 'red' else 'red'
        for group, size in ((team, 2), (enemy, 3)):
            others = [
                slot[0] for i, slot in enumerate(self.haxphysics.bodies[group])
                if slot is not None and not (group == team and i == index)
            ]
            others.sort(key=lambda b: me.position.get_distance(b.position))
            for b in others:
                features += [
                    1.0,
                    sign * (b.position.x - me.position.x) / self.game_width,
                    (b.position.y - me.position.y) / self.game_height,
                    sign * b.velocity.x / self.haxphysics.max_player_speed,
                    b.velocity.y / self.haxphysics.max_player_speed,
                ]
            features += [0.0] * 5 * (size - len(others))

        return features