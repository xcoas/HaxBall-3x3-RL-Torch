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
                impulse = (float(action[0]*self.move_scale), float(action[1]*self.move_scale))
                kick = action[2]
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