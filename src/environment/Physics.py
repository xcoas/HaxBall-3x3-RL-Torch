import pymunk as pk

class HaxPhysics():
    def __init__(self, haxenv):
        self.haxenv = haxenv
        self.space = pk.Space()
        self.space.gravity = (0, 0)
        self.space.damping = 0.92
        self.space.iterations = 15
        self.space.collision_slop = 0.5
        self.space.collision_bias = 0.1

        self.max_player_speed = 100.0
        self.max_ball_speed = 900.0
        self.move_scale = 62.5

        self.bodies = {
            'red': [],
            'blue': [],
            'ball': None
        }

        # Add walls
        for wall in self.haxenv.walls:
            body = pk.Body(body_type=pk.Body.STATIC)
            shape = pk.Segment(body, wall[0], wall[1], 5)
            shape.elasticity = 0.8
            shape.friction = 0.2
            self.space.add(body, shape)

        # Add the ball
        body = pk.Body(1, float('inf'))
        body.position = self.haxenv.ball_position
        shape = pk.Circle(body, self.haxenv.ball_radius)
        shape.elasticity = 0.9
        shape.friction = 0.5
        self.bodies['ball'] = body
        self.space.add(body, shape)

        # Add players
        for team, positions in self.haxenv.players_positions.items():
            for pos in positions:
                body = pk.Body(25, float('inf'))
                body.position = pos
                shape = pk.Circle(body, self.haxenv.player_radius)
                shape.elasticity = 0.5
                shape.friction = 0.2
                self.bodies[team].append((body, 0))
                self.space.add(body, shape)

    def reset(self):
        # Reset ball position
        self.bodies['ball'].position = self.haxenv.ball_position
        self.bodies['ball'].velocity = (0, 0)

        # Reset player positions
        for team, positions in self.haxenv.players_positions.items():
            for i, pos in enumerate(positions):
                self.bodies[team][i][0].position = pos
                self.bodies[team][i][0].velocity = (0, 0)
                self.bodies[team][i] = (self.bodies[team][i][0], 0)  # Reset kick status

    def _clamp_speed(self, body, max_speed):
        speed = body.velocity.length
        if speed > max_speed:
            body.velocity = body.velocity * (max_speed / speed)

    def _apply_team_actions(self, team, actions):
        for i, action in enumerate(actions):
            if i < len(self.bodies[team]):
                move_x = max(-1.0, min(1.0, float(action[0])))
                move_y = max(-1.0, min(1.0, float(action[1])))
                impulse = (move_x * self.move_scale, move_y * self.move_scale)
                kick = float(action[2]) >= 0.5
                self.bodies[team][i] = (self.bodies[team][i][0], kick)
                self.bodies[team][i][0].apply_impulse_at_local_point(impulse)

                if kick and self.bodies['ball'] is not None and self.bodies[team][i][0].position.get_distance(self.bodies['ball'].position) < self.haxenv.player_radius + self.haxenv.ball_radius + 10:
                    ball_body = self.bodies['ball']
                    direction = (ball_body.position - self.bodies[team][i][0].position).normalized()
                    ball_body.apply_impulse_at_local_point(direction * 100)

    def step(self, dt, actions_blue, actions_red):
        self._apply_team_actions('blue', actions_blue)
        self._apply_team_actions('red', actions_red)

        self.haxenv.current_game_len += 1
        player_damping = 0.96
        for team in ('blue', 'red'):
            for body, _ in self.bodies[team]:
                body.velocity = body.velocity * player_damping
                self._clamp_speed(body, self.max_player_speed)

        if self.bodies['ball'] is not None:
            self._clamp_speed(self.bodies['ball'], self.max_ball_speed)

        self.space.step(dt)
        self._keep_players_on_screen()

    def _keep_players_on_screen(self):
        radius = self.haxenv.player_radius
        min_x, max_x = radius, self.haxenv.game_width - radius
        min_y, max_y = radius, self.haxenv.game_height - radius

        for team in ('blue', 'red'):
            for body, _ in self.bodies[team]:
                x, y = body.position
                clamped_x = max(min_x, min(max_x, x))
                clamped_y = max(min_y, min(max_y, y))
                velocity_x, velocity_y = body.velocity

                if clamped_x != x:
                    velocity_x = 0.0
                if clamped_y != y:
                    velocity_y = 0.0

                body.position = (clamped_x, clamped_y)
                body.velocity = (velocity_x, velocity_y)