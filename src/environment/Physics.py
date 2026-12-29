import pymunk as pk
import random

class HaxPhysics():
    def __init__(self, haxenv):
        self.haxenv = haxenv
        self.config = self.haxenv.config
        self.space = pk.Space()
        self.space.gravity = (0, 0)
        self.space.damping = 0.92
        self.space.iterations = 15
        self.space.collision_slop = 0.5
        self.space.collision_bias = 0.1

        self.max_player_speed = 250.0
        self.max_ball_speed = 900.0
        self.move_scale = 100.0

        self.ball_stuck_ticks = 0
        self.ball_stuck_threshold = 90
        self.ball_stuck_speed_limit = 18.0
        self.ball_corner_margin = self.haxenv.ball_radius + 30
        self.ball_unstuck_this_step = False

        self.init_physics()

    def reset(self, new_physics=False):
        self.config = self.haxenv.config
        self.ball_unstuck_this_step = False

        if new_physics:
            self.init_physics()

        else:
            self.bodies['ball'].position = self.haxenv.ball_position
            self.bodies['ball'].velocity = (0, 0)

            self.ball_stuck_ticks = 0

            config = getattr(self.haxenv, "config", None)
            use_random_pos = bool(getattr(config, "random_positions", False))
            spread = float(getattr(config, "random_positions_spread", 1.0))
            spawned_positions = []

            for team, positions in self.haxenv.players_positions.items():
                modes = config.bots_modes.get(team, ["off"] * 3) if config else ["ppo"] * 3
                for slot_idx, pos in enumerate(positions):
                    mode = modes[slot_idx] if slot_idx < len(modes) else "off"
                    current = self.bodies[team][slot_idx]
                    current_shape = self.shapes[team][slot_idx]

                    if mode == "off":
                        if current is not None:
                            body, _, _ = current
                            if current_shape is not None and current_shape in self.space.shapes:
                                self.space.remove(current_shape)
                            if body in self.space.bodies:
                                self.space.remove(body)
                        self.bodies[team][slot_idx] = None
                        self.shapes[team][slot_idx] = None
                        continue

                    if current is None:
                        body = pk.Body(25, float('inf'))
                        shape = pk.Circle(body, self.haxenv.player_radius)
                        shape.elasticity = 0.5
                        shape.friction = 0.2
                        self.space.add(body, shape)
                    else:
                        body, _, _ = current
                        shape = current_shape

                    if use_random_pos:
                        spawn_pos = self._sample_side_position(
                            team=team,
                            origin_pos=pos,
                            spread=spread,
                            occupied=spawned_positions,
                        )
                    else:
                        spawn_pos = pos

                    spawned_positions.append(spawn_pos)

                    body.position = spawn_pos
                    body.velocity = (0, 0)
                    self.bodies[team][slot_idx] = (body, 0, True)
                    self.shapes[team][slot_idx] = shape

    def init_physics(self):
        self.bodies = {
            'red': [None, None, None],
            'blue': [None, None, None],
            'ball': None,
        }
        self.shapes = {
            'red': [None, None, None],
            'blue': [None, None, None],
        }

        self.space = pk.Space()
        self.space.gravity = (0, 0)
        self.space.damping = 0.92
        self.space.iterations = 15
        self.space.collision_slop = 0.5
        self.space.collision_bias = 0.1

        for wall in self.haxenv.walls:
            body = pk.Body(body_type=pk.Body.STATIC)
            shape = pk.Segment(body, wall[0], wall[1], 5)
            shape.elasticity = 0.8
            shape.friction = 0.2
            self.space.add(body, shape)

        body = pk.Body(1, float('inf'))
        body.position = self.haxenv.ball_position
        shape = pk.Circle(body, self.haxenv.ball_radius)
        shape.elasticity = 0.9
        shape.friction = 0.5
        self.bodies['ball'] = body
        self.shapes['ball'] = shape
        self.space.add(body, shape)

        config = getattr(self.haxenv, "config", None)
        use_random_pos = bool(getattr(config, "random_positions", False))
        spread = float(getattr(config, "random_positions_spread", 1.0))
        spawned_positions = []

        for team, positions in self.haxenv.players_positions.items():
            modes = (
                self.haxenv.config.bots_modes.get(team, ["off"] * len(positions))
                if getattr(self.haxenv, "config", None) is not None
                else ["ppo"] * len(positions)
            )
            for slot_idx, pos in enumerate(positions):
                mode = modes[slot_idx] if slot_idx < len(modes) else "off"
                if mode == "off":
                    continue
                
                if use_random_pos:
                    spawn_pos = self._sample_side_position(
                        team=team,
                        origin_pos=pos,
                        spread=spread,
                        occupied=spawned_positions,
                    )
                else:
                    spawn_pos = pos

                spawned_positions.append(spawn_pos)

                player_body = pk.Body(25, float('inf'))
                player_body.position = spawn_pos
                shape = pk.Circle(player_body, self.haxenv.player_radius)
                shape.elasticity = 0.5
                shape.friction = 0.2
                self.bodies[team][slot_idx] = (player_body, 0, True)
                self.shapes[team][slot_idx] = shape
                self.space.add(player_body, shape)

    def _sample_side_position(
        self,
        team: str,
        origin_pos: tuple[float, float],
        spread: float = 1.0,
        occupied: list | None = None,
        max_tries: int = 25,
    ) -> tuple[float, float]:
        spread = max(0.0, min(1.0, float(spread)))
        radius = self.haxenv.player_radius
        occupied = occupied or []

        corners = (
            self.haxenv.left_side_corners
            if team == "blue"
            else self.haxenv.right_side_corners
        )

        side_min_x = min(p[0] for p in corners) + radius
        side_max_x = max(p[0] for p in corners) - radius
        side_min_y = min(p[1] for p in corners) + radius
        side_max_y = max(p[1] for p in corners) - radius

        side_width = max(0.0, side_max_x - side_min_x)
        side_height = max(0.0, side_max_y - side_min_y)
        rx = spread * (side_width * 0.5)
        ry = spread * (side_height * 0.5)

        base_x = max(side_min_x, min(side_max_x, origin_pos[0]))
        base_y = max(side_min_y, min(side_max_y, origin_pos[1]))

        low_x = max(side_min_x, base_x - rx)
        high_x = min(side_max_x, base_x + rx)
        low_y = max(side_min_y, base_y - ry)
        high_y = min(side_max_y, base_y + ry)

        if spread == 0.0:
            return (base_x, base_y)

        fallback = (random.uniform(low_x, high_x), random.uniform(low_y, high_y))
        if not occupied:
            return fallback

        min_dist_sq = (radius * 2.2) ** 2
        for _ in range(max_tries):
            candidate = (random.uniform(low_x, high_x), random.uniform(low_y, high_y))
            if all(
                (candidate[0] - ox) ** 2 + (candidate[1] - oy) ** 2 >= min_dist_sq
                for ox, oy in occupied
            ):
                return candidate

        return fallback

    def _clamp_speed(self, body, max_speed):
        speed = body.velocity.length
        if speed > max_speed:
            body.velocity = body.velocity * (max_speed / speed)

    def _apply_team_actions(self, team, actions):
        for i, action in enumerate(actions):
            if i < len(self.bodies[team]) and self.bodies[team][i] is not None:
                body, _, active = self.bodies[team][i]
                if not active:
                    continue

                move_x = max(-1.0, min(1.0, float(action[0])))
                move_y = max(-1.0, min(1.0, float(action[1])))
                impulse = (move_x * self.move_scale, move_y * self.move_scale)

                kick_val = max(0.0, min(1.0, float(action[2])))
                if kick_val in (0.0, 1.0):
                    kick = kick_val == 1.0
                else:
                    kick = random.random() < kick_val
                self.bodies[team][i] = (body, kick, True)
                body.apply_impulse_at_local_point(impulse)

                if kick and self.bodies['ball'] is not None and body.position.get_distance(self.bodies['ball'].position) < self.haxenv.player_radius + self.haxenv.ball_radius + 5:
                    ball_body = self.bodies['ball']
                    direction = (ball_body.position - body.position).normalized()
                    ball_body.apply_impulse_at_local_point(direction * 100)

    def _is_ball_in_corner(self):
        ball_x, ball_y = self.bodies['ball'].position
        in_left_corner = (
            ball_x < self.haxenv.goal_offset + self.ball_corner_margin
            and (
                ball_y < self.ball_corner_margin
                or ball_y > self.haxenv.game_height - self.ball_corner_margin
            )
        )
        in_right_corner = (
            ball_x > self.haxenv.game_width - self.haxenv.goal_offset - self.ball_corner_margin
            and (
                ball_y < self.ball_corner_margin
                or ball_y > self.haxenv.game_height - self.ball_corner_margin
            )
        )
        return in_left_corner or in_right_corner

    def _handle_stuck_ball(self):
        ball = self.bodies['ball']
        if ball is None:
            return

        ball_velocity = ball.velocity.length
        if self._is_ball_in_corner() and ball_velocity < self.ball_stuck_speed_limit:
            self.ball_stuck_ticks += 1
        else:
            self.ball_stuck_ticks = max(0, self.ball_stuck_ticks - 1)

        if self.ball_stuck_ticks > self.ball_stuck_threshold:
            ball.position = (self.haxenv.game_width / 2, self.haxenv.game_height / 2)
            ball.velocity = (0, 0)
            self.ball_stuck_ticks = 0
            self.ball_unstuck_this_step = True

    def step(self, dt, actions_blue, actions_red):
        self.ball_unstuck_this_step = False
        self._apply_team_actions('blue', actions_blue)
        self._apply_team_actions('red', actions_red)

        player_damping = 0.96
        for team in ('blue', 'red'):
            for slot in self.bodies[team]:
                if slot is None:
                    continue
                body, _, active = slot
                if not active:
                    continue
                body.velocity = body.velocity * player_damping
                self._clamp_speed(body, self.max_player_speed)

        if self.bodies['ball'] is not None:
            self._clamp_speed(self.bodies['ball'], self.max_ball_speed)

        self.space.step(dt)
        self._keep_players_on_screen()
        self._handle_stuck_ball()

    def _keep_players_on_screen(self):
        radius = self.haxenv.player_radius
        min_x, max_x = radius, self.haxenv.game_width - radius
        min_y, max_y = radius, self.haxenv.game_height - radius

        for team in ('blue', 'red'):
            for slot in self.bodies[team]:
                if slot is None:
                    continue
                body, _, active = slot
                if not active:
                    continue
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