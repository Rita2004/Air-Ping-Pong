"""Ursina scene pieces shared by the game and the viewer: room, table, paddle, arm, ball."""
from __future__ import annotations

from ursina import AmbientLight, DirectionalLight, Entity, Vec3, color

from pong3d.protocol import NET_HEIGHT, NET_OVERHANG, TABLE_HEIGHT, TABLE_LENGTH, TABLE_WIDTH

from .physics import BALL_RADIUS


def enable_lighting() -> DirectionalLight:
    """Lit materials and a sun with real-time shadows. Call before building entities."""
    from ursina.shaders import lit_with_shadows_shader
    Entity.default_shader = lit_with_shadows_shader
    sun = DirectionalLight(shadows=True)
    sun.look_at(Vec3(0.35, -1.0, 0.5))
    AmbientLight(color=color.rgba(0.7, 0.7, 0.75, 1.0))
    return sun


def build_room() -> None:
    Entity(model="plane", scale=(16, 1, 20), color=color.rgb(0.42, 0.36, 0.3))           # floor
    Entity(model="cube", scale=(16, 4, 0.1), position=(0, 2, 8), color=color.rgb(0.3, 0.33, 0.4))   # far wall
    for sx in (-1, 1):                                                                     # side walls
        Entity(model="cube", scale=(0.1, 4, 20), position=(sx * 6, 2, 0), color=color.rgb(0.32, 0.35, 0.42))
    # court barriers, low and dark, as in a real hall
    for z in (-4.2, 4.2):
        Entity(model="cube", scale=(7, 0.7, 0.03), position=(0, 0.35, z), color=color.rgb(0.12, 0.2, 0.35))


def build_table() -> None:
    top = TABLE_HEIGHT
    Entity(model="cube", scale=(TABLE_WIDTH, 0.025, TABLE_LENGTH), position=(0, top - 0.0125, 0),
           color=color.rgb(0.05, 0.25, 0.45))
    line = color.rgb(0.95, 0.95, 0.95)
    w = 0.02
    for x in (-TABLE_WIDTH / 2 + w / 2, TABLE_WIDTH / 2 - w / 2):
        Entity(model="cube", scale=(w, 0.002, TABLE_LENGTH), position=(x, top + 0.001, 0), color=line)
    for z in (-TABLE_LENGTH / 2 + w / 2, TABLE_LENGTH / 2 - w / 2):
        Entity(model="cube", scale=(TABLE_WIDTH, 0.002, w), position=(0, top + 0.001, z), color=line)
    Entity(model="cube", scale=(0.003, 0.002, TABLE_LENGTH), position=(0, top + 0.001, 0), color=line)
    Entity(model="cube", scale=(TABLE_WIDTH + 2 * NET_OVERHANG, NET_HEIGHT, 0.004),
           position=(0, top + NET_HEIGHT / 2, 0), color=color.rgba(0.92, 0.92, 0.92, 0.55))
    Entity(model="cube", scale=(TABLE_WIDTH + 2 * NET_OVERHANG, 0.012, 0.006),
           position=(0, top + NET_HEIGHT - 0.006, 0), color=color.rgb(0.95, 0.95, 0.95))   # net cord
    for sx in (-1, 1):
        Entity(model="cube", scale=(0.02, NET_HEIGHT, 0.03),
               position=(sx * (TABLE_WIDTH / 2 + NET_OVERHANG), top + NET_HEIGHT / 2, 0),
               color=color.rgb(0.1, 0.1, 0.1))                                          # net posts
        for sz in (-1, 1):
            Entity(model="cube", scale=(0.05, top, 0.05),
                   position=(sx * (TABLE_WIDTH / 2 - 0.15), top / 2, sz * (TABLE_LENGTH / 2 - 0.3)),
                   color=color.rgb(0.15, 0.15, 0.15))


def build_paddle(forehand=color.rgb(0.8, 0.1, 0.1), backhand=color.rgb(0.08, 0.08, 0.08)) -> Entity:
    """Root at the blade center. Local +y = handle to tip, local +z = forehand rubber."""
    root = Entity()
    Entity(parent=root, model="sphere", scale=(0.15, 0.158, 0.006), z=0.004, color=forehand)
    Entity(parent=root, model="sphere", scale=(0.15, 0.158, 0.006), z=-0.004, color=backhand)
    Entity(parent=root, model="cube", scale=(0.026, 0.10, 0.024), y=-0.125, color=color.rgb(0.75, 0.6, 0.4))
    return root


class Segment(Entity):
    """A box stretched between two points (upper arm, forearm)."""

    def __init__(self, thickness, **kw):
        super().__init__(model="cube", **kw)
        self.thickness = thickness

    def between(self, a, b):
        a, b = Vec3(*a), Vec3(*b)
        length = max((b - a).length(), 1e-4)
        self.position = (a + b) / 2
        self.look_at(b)
        self.scale = (self.thickness, self.thickness, length)


class Arm:
    SKIN = color.rgb(0.85, 0.7, 0.55)

    def __init__(self):
        self.upper = Segment(0.07, color=self.SKIN)
        self.fore = Segment(0.06, color=self.SKIN)
        self.joints = [Entity(model="sphere", scale=s, color=self.SKIN) for s in (0.09, 0.075, 0.06)]

    def set(self, shoulder, elbow, wrist):
        self.upper.between(shoulder, elbow)
        self.fore.between(elbow, wrist)
        for j, p in zip(self.joints, (shoulder, elbow, wrist)):
            j.position = p

    @property
    def enabled(self):
        return self.upper.enabled

    @enabled.setter
    def enabled(self, value):
        for e in (self.upper, self.fore, *self.joints):
            e.enabled = value


class BallView:
    """The ball, a blob shadow under it (helps judge height) and a short trail."""

    def __init__(self, trail: int = 10):
        self.ball = Entity(model="sphere", scale=2 * BALL_RADIUS, color=color.rgb(1.0, 0.62, 0.15))
        self.shadow = Entity(model="sphere", scale=(0.04, 0.001, 0.04), color=color.rgba(0, 0, 0, 0.45))
        self.trail = [Entity(model="sphere", scale=2 * BALL_RADIUS * (1 - i / (trail + 2)),
                             color=color.rgba(1.0, 0.7, 0.3, 0.35 * (1 - i / trail))) for i in range(trail)]
        self._hist = []

    def set(self, pos, half_w: float, half_l: float):
        self.ball.position = pos
        over_table = abs(pos[0]) <= half_w and abs(pos[2]) <= half_l and pos[1] >= TABLE_HEIGHT
        ground = TABLE_HEIGHT + 0.002 if over_table else 0.002
        h = max(0.0, pos[1] - ground)
        self.shadow.position = (pos[0], ground, pos[2])
        size = 0.04 + 0.05 * min(h, 1.0)
        self.shadow.scale = (size, 0.001, size)
        self.shadow.alpha = max(0.1, 0.5 - 0.35 * min(h, 1.0))
        self._hist.insert(0, pos)
        del self._hist[len(self.trail) * 2:]
        for i, e in enumerate(self.trail):
            k = 2 * i + 2
            if k < len(self._hist):
                e.enabled = True
                e.position = self._hist[k]
            else:
                e.enabled = False

    def clear_trail(self):
        self._hist.clear()
