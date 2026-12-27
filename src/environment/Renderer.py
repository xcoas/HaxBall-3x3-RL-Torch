import pygame as pg
import pygame.freetype

class HaxRenderer():
    def __init__(self, width, height, haxphysics):
        self.width = width
        self.height = height
        self.haxphysics = haxphysics
        pg.init()
        self.screen = pg.display.set_mode((width, height))
        pg.display.set_caption("HaxBall 3v3")
        self.clock = pg.time.Clock()
        self.GAME_FONT = pygame.freetype.SysFont("Arial", 26, bold=True)
        self.last_score_text = "0 : 0"

    def render(self, score_text=None):
        pg.event.pump()  # Process event queue to keep the window responsive
        self.screen.fill((0, 128, 0))

        # Draw walls
        for wall in self.haxphysics.haxenv.walls:
            pg.draw.line(self.screen, (255, 255, 255), wall[0], wall[1], 5)

        # Draw Players
        for team in ('blue', 'red'):
            bodies = self.haxphysics.bodies.get(team, [])
            color = (0, 0, 255) if team == 'blue' else (255, 0, 0)
            for slot in bodies:
                if slot is None:
                    continue
                body, kicked, active = slot
                if not active:
                    continue
                pos = (int(body.position[0]), int(body.position[1]))
                pg.draw.circle(self.screen, color, pos, self.haxphysics.haxenv.player_radius)
                if kicked:
                    pg.draw.circle(self.screen, (255, 255, 0), pos, self.haxphysics.haxenv.player_radius, 2)

        # Draw Ball
        for body in [self.haxphysics.bodies['ball']]:
            pg.draw.circle(self.screen, (255, 255, 255), (int(body.position[0]), int(body.position[1])), self.haxphysics.haxenv.ball_radius)

        if score_text is not None:
            self.last_score_text = str(score_text)

        if score_text:
            text_surface, rect = self.GAME_FONT.render(self.last_score_text, (255, 255, 255))
            rect.midtop = (self.width // 2, 12)
            self.screen.blit(text_surface, rect)

        pg.display.flip()  # Update the display
        self.clock.tick(60)