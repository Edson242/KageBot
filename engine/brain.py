from collections import defaultdict, deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import time

DEFAULT_PARAMS = {
    "power_scale": 620.0,
    "melee_power": 2.65,
    "orbit_distance": 280.0,
    "wall_weight": 0.12,
    "wave_weight": 1.0,
    "melee_repulsion": 0.30,
    "center_weight": 0.16,
}

PARAM_LIMITS = {
    "power_scale": (350, 850),
    "melee_power": (1.3, 3),
    "orbit_distance": (180, 420),
    "wall_weight": (0.05, 0.40),
    "wave_weight": (0.5, 2.5),
    "melee_repulsion": (0.12, 0.85),
    "center_weight": (0.03, 0.6),
}


def parameters(overrides=None):
    out = DEFAULT_PARAMS.copy()
    for key, value in (overrides or {}).items():
        if (
            key not in PARAM_LIMITS
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not PARAM_LIMITS[key][0] <= value <= PARAM_LIMITS[key][1]
        ):
            raise ValueError(f"Invalid parameter: {key}={value}")
        out[key] = float(value)
    return out


def load_parameters(path):
    p = Path(path)
    return parameters(json.loads(p.read_text(encoding="utf-8")) if p.exists() else None)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def norm(a):
    return (a + 180) % 360 - 180


def sign(a):
    return 1 if a >= 0 else -1


def dist(a, b):
    return math.hypot(b[0] - a[0], b[1] - a[1])


def angle(a, b):
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def project(p, a, d):
    r = math.radians(a)
    return p[0] + math.cos(r) * d, p[1] + math.sin(r) * d


def bullet_speed(p):
    return 20 - 3 * p


def damage(p):
    return 4 * p + 2 * max(0, p - 1)


def lethal(e):
    return e / 4 if e <= 4 else (e + 2) / 6


def mea(p):
    return math.degrees(math.asin(8 / bullet_speed(p)))


def kernel(x, width):
    return 1 / (1 + (x / width) ** 2)


def next_speed(v, goal):
    if v * goal < 0:
        if abs(v) >= 2:
            return v - 2 * sign(v)
        limit = 1 - abs(v) / 2
        return clamp(goal, -limit, limit)
    step = 1 if abs(goal) > abs(v) else 2
    return v + clamp(goal - v, -step, step)


@dataclass(slots=True)
class Pose:
    x: float
    y: float
    heading: float
    speed: float

    @property
    def p(self):
        return self.x, self.y


@dataclass(slots=True)
class State(Pose):
    tick: int
    energy: float
    gun: float
    radar: float
    heat: float
    count: int


@dataclass(slots=True)
class Scan(Pose):
    tick: int
    energy: float
    id: int


@dataclass(slots=True)
class Enemy(Scan):
    turn: float = 0.0
    accel: float = 0.0
    lateral: int = 1
    next_shot: int = 0
    history: deque = field(default_factory=lambda: deque(maxlen=140))


@dataclass(slots=True)
class Incoming:
    origin: tuple
    tick: int
    power: float
    bearing: float
    side: int
    id: int
    context: tuple
    confidence: float
    linear_gf: float

    def radius(self, t):
        return max(0, t - self.tick) * bullet_speed(self.power)

    def gf(self, p):
        return clamp(norm(angle(self.origin, p) - self.bearing) * self.side / mea(self.power), -1.5, 1.5)


@dataclass(slots=True)
class Virtual:
    origin: tuple
    tick: int
    power: float
    bearing: float
    side: int
    id: int
    context: tuple
    aims: dict


@dataclass(slots=True)
class Action:
    turn: float = 0.0
    speed: float = 8.0
    gun: float = 0.0
    radar: float = 45.0
    fire: float = 0.0
    mode: str = "SEARCH"
    model: str = "none"


class Model:
    def __init__(self):
        self.gun_hist = defaultdict(lambda: [0.0] * 31)
        self.surf_hist = defaultdict(lambda: [0.0] * 31)
        self.gun_scores = defaultdict(
            lambda: {
                "direct": [0.22, 1.0],
                "linear": [0.43, 1.0],
                "circular": [0.40, 1.0],
                "pattern": [0.40, 1.0],
                "guess": [0.33, 1.0],
            }
        )
        self.stats = defaultdict(int)

    @staticmethod
    def index(gf):
        return int(round((clamp(gf, -1, 1) + 1) * 15))

    def learn(self, hist, key, gf, amount=1.0):
        i = self.index(gf)
        for k in (key, (key[0],)):
            arr = hist[k]
            for j in range(31):
                arr[j] = arr[j] * 0.995 + amount * kernel(j - i, 1.35)

    def bins(self, hist, key):
        local = hist.get(key, [0.0] * 31)
        glob = hist.get((key[0],), [0.0] * 31)
        return [a + 0.28 * b for a, b in zip(local, glob)]


class Brain:
    def __init__(self, w, h, cooling=0.1, model=None, seed=None, params=None):
        self.params = parameters(params)
        self.w = w
        self.h = h
        self.cooling = max(0.001, cooling)
        self.model = model or Model()
        self.rng = random.Random(seed)
        self.enemies = {}
        self.incoming = []
        self.virtual = []
        self.positions = {}
        self.corrections = defaultdict(list)
        self.dead = set()
        self.target = None
        self.last_virtual = {}
        self.orbit = self.rng.choice([-1, 1])
        self.next_flip = 0
        self.last_move = None
        self.last_move_tick = -100
        self.last_radar = 1
        self.cache = None
        self.recover_until = -1
        self.last_count = None
        self.last_fire_model = "none"

    def wall(self, p):
        return min(p[0], p[1], self.w - p[0], self.h - p[1])

    def bound(self, p):
        return clamp(p[0], 18, self.w - 18), clamp(p[1], 18, self.h - 18)

    def context(self, id, d, lat, wall):
        return id, min(3, int(d / 180)), min(2, int(abs(lat) / 3)), int(wall < 85)

    def correction(self, id, t, delta):
        self.corrections[id].append((t, delta))

    def death(self, id):
        self.dead.add(id)
        self.enemies.pop(id, None)
        self.virtual = [w for w in self.virtual if w.id != id]
        if self.target == id:
            self.target = None
            self.cache = None

    def observe_self(self, s):
        self.positions[s.tick] = s
        self.positions = {t: p for t, p in self.positions.items() if t >= s.tick - 40}

    def scan(self, q, s):
        if q.id in self.dead:
            return
        prev = self.enemies.get(q.id)
        if prev and q.tick <= prev.tick:
            return
        b = angle(s.p, q.p)
        lat = q.speed * math.sin(math.radians(q.heading - b))
        e = Enemy(q.x, q.y, q.heading, q.speed, q.tick, q.energy, q.id)
        e.lateral = sign(lat) if abs(lat) > 0.2 else (prev.lateral if prev else 1)
        if prev:
            dt = q.tick - prev.tick
            e.history = prev.history
            e.next_shot = prev.next_shot
            e.turn = clamp(norm(q.heading - prev.heading) / dt, -10, 10)
            e.accel = clamp((q.speed - prev.speed) / dt, -2, 2)
            known = sum(d for t, d in self.corrections[q.id] if prev.tick < t <= q.tick)
            drop = prev.energy - q.energy + known
            self.corrections[q.id] = [(t, d) for t, d in self.corrections[q.id] if t > q.tick]
            if 0.099 <= drop <= 3.001 and dt <= (3 if s.count == 1 else 9) and q.tick >= e.next_shot - 1:
                p = clamp(drop, 0.1, 3)
                fired = q.tick - 1
                own = self.positions.get(fired, self.positions.get(prev.tick, s))
                origin = project(prev.p, prev.heading, prev.speed * max(0, fired - prev.tick))
                origin = self.bound(origin)
                bearing = angle(origin, own.p)
                lateral = own.speed * math.sin(math.radians(own.heading - bearing))
                side = sign(lateral)
                c = self.context(q.id, dist(origin, own.p), lateral, self.wall(own.p))
                linear = clamp(
                    math.degrees(math.asin(clamp(abs(lateral) / bullet_speed(p), -0.99, 0.99))) / mea(p),
                    -1,
                    1,
                )
                conf = (1.0 if s.count == 1 else 0.42) / (1 + 0.15 * (dt - 1))
                if self.wall(q.p) < 20 and abs(prev.speed) > 3 and abs(q.speed) < 1:
                    conf *= 0.2
                self.incoming.append(Incoming(origin, fired, p, bearing, side, q.id, c, conf, linear))
                self.cache = None
                e.next_shot = fired + max(1, math.ceil((1 + p / 5) / self.cooling) - 1)
                self.model.stats["inferred_waves"] += 1
        else:
            self.corrections[q.id] = [(t, d) for t, d in self.corrections[q.id] if t > q.tick]
        e.history.append((q.tick, q.heading, q.speed, q.x, q.y))
        self.enemies[q.id] = e
        self.resolve_virtual(e, prev)

    def resolve_virtual(self, e, prev):
        keep = []
        for w in self.virtual:
            if w.id != e.id:
                keep.append(w)
                continue
            radius = (e.tick - w.tick) * bullet_speed(w.power)
            d = dist(w.origin, e.p)
            if radius < d:
                keep.append(w)
                continue
            if not prev or e.tick - prev.tick > 9:
                continue
            old = dist(w.origin, prev.p) - (prev.tick - w.tick) * bullet_speed(w.power)
            new = d - radius
            frac = clamp(old / max(0.001, old - new), 0, 1)
            p = (prev.x + (e.x - prev.x) * frac, prev.y + (e.y - prev.y) * frac)
            actual = angle(w.origin, p)
            gf = norm(actual - w.bearing) * w.side / mea(w.power)
            self.model.learn(self.model.gun_hist, w.context, gf)
            scores = self.model.gun_scores[w.context]
            global_scores = self.model.gun_scores[(w.id,)]
            width = max(1.0, math.degrees(math.atan2(17, dist(w.origin, p))))
            for name, a in w.aims.items():
                reward = kernel(norm(a - actual), width)
                for table in (scores, global_scores):
                    pair = table[name]
                    pair[0] = 0.97 * pair[0] + reward
                    pair[1] = 0.97 * pair[1] + 1
            self.model.stats["virtual_resolved"] += 1
        self.virtual = keep

    def hit(self, id, power, xy, direction, t):
        self.correction(id, t, 3 * power)
        self.model.stats["received"] += 1
        candidates = [w for w in self.incoming if w.id == id and abs(w.power - power) < 0.18]
        if candidates:
            w = min(candidates, key=lambda w: abs(w.radius(t) - dist(w.origin, xy)))
            if abs(w.radius(t) - dist(w.origin, xy)) < 55:
                self.model.learn(self.model.surf_hist, w.context, w.gf(xy), 2.0)
                self.incoming.remove(w)
                self.model.stats["matched_waves"] += 1
                return
        self.orbit *= -1
        self.next_flip = t + 12
        self.cache = None

    def predict(self, e, t):
        p = e.p
        h = e.heading
        v = e.speed
        for _ in range(min(20, max(0, t - e.tick))):
            h += e.turn
            raw = project(p, h, v)
            p = self.bound(raw)
            if raw != p:
                break
        return p, h, v

    def choose_target(self, s):
        candidates = [e for e in self.enemies.values() if s.tick - e.tick <= 35]
        if not candidates:
            if self.target is not None:
                self.cache = None
            self.target = None
            return None

        def cost(e):
            d = dist(s.p, e.p)
            age = s.tick - e.tick
            return (
                d
                + age * 15
                + min(e.energy, 100) * 0.65
                - (55 if e.id == self.target else 0)
                - (45 if e.energy < 12 else 0)
            )

        e = min(candidates, key=cost)
        if self.target != e.id:
            self.cache = None
        self.target = e.id
        return e

    def pattern(self, e):
        h = list(e.history)
        if len(h) < 18:
            return None
        seq = [(norm(b[1] - a[1]), b[2], b[0] - a[0]) for a, b in zip(h, h[1:])]
        if any(x[2] != 1 for x in seq[-6:]):
            return None
        ref = seq[-6:]
        best = None
        besterr = 1e9
        for i in range(6, len(seq) - 12, 2):
            head = seq[i - 6 : i]
            if any(x[2] != 1 for x in head):
                continue
            err = sum((a[0] - b[0]) ** 2 * 0.3 + (a[1] - b[1]) ** 2 for a, b in zip(ref, head))
            if err < besterr:
                besterr = err
                best = i
        if best is None or besterr > 60:
            return None
        result = []
        for a in seq[best:-6]:
            if a[2] != 1:
                break
            result.append(a[:2])
        return result if len(result) >= 8 else None

    def aims(self, s, e, p, origin):
        pos, h, v = self.predict(e, s.tick)
        bearing = angle(origin, pos)
        d = dist(origin, pos)
        side = sign(v * math.sin(math.radians(h - bearing))) if abs(v) > 0.3 else e.lateral
        context = self.context(e.id, d, v * math.sin(math.radians(h - bearing)), self.wall(pos))
        bs = bullet_speed(p)
        result = {"direct": bearing}
        pattern = self.pattern(e) if s.tick - e.tick <= 2 else None
        for name in ("linear", "circular", "pattern"):
            if name == "pattern" and not pattern:
                continue
            q = pos
            hd = h
            speed = v
            for k in range(1, min(130, int(math.hypot(self.w, self.h) / bs) + 5)):
                if name == "circular":
                    hd += e.turn
                elif name == "pattern":
                    if k <= len(pattern):
                        delta, speed = pattern[k - 1]
                        hd += delta
                    else:
                        hd += e.turn
                raw = project(q, hd, speed)
                q = self.bound(raw)
                if raw != q:
                    speed = 0
                if bs * k >= dist(origin, q):
                    break
            result[name] = angle(origin, q)
        bins = self.model.bins(self.model.gun_hist, context)
        if max(bins) > 1.2:
            i = max(range(31), key=lambda i: bins[i])
            result["guess"] = bearing + side * (i / 15 - 1) * mea(p)
        return result, bearing, side, context

    def gun_score(self, context, name):
        a = self.model.gun_scores[context][name]
        b = self.model.gun_scores[(context[0],)][name]
        return (a[0] + 0.35 * b[0]) / (a[1] + 0.35 * b[1])

    def gun(self, s, e, a):
        if not e or s.energy <= 0.15:
            return
        age = s.tick - e.tick
        d = dist(s.p, e.p)
        power = clamp(self.params["power_scale"] / max(100, d), 0.9, 3.0)
        if s.count > 1:
            power = min(power, self.params["melee_power"])
        if s.energy < 23:
            power = min(power, max(0.35, s.energy / 10))
        if s.energy + 15 < e.energy and d > 330:
            power = min(power, 1.65)
        power = min(power, max(0.1, lethal(e.energy) + 0.04), s.energy - 0.12)
        if power < 0.1:
            return
        origin = s.p
        aims, b, side, c = self.aims(s, e, power, origin)

        def quality(name):
            score = self.gun_score(c, name)
            if abs(e.speed) < 0.2 and name == "direct":
                score += 0.30
            if name == "circular" and abs(e.turn) > 0.4:
                score += 0.07
            if name == "linear" and abs(e.turn) < 0.3:
                score += 0.07
            if name == "pattern":
                score += 0.025
            return score

        name = max(aims, key=quality)
        aim = aims[name]
        a.model = name
        a.gun = clamp(norm(aim - s.gun), -20, 20)
        tolerance = clamp(math.degrees(math.atan2(13, max(20, d))), 0.7, 12.0)
        fresh = age <= (2 if s.count == 1 else (3 if d < 220 else 5))
        if fresh and s.heat <= 1e-6 and abs(norm(aim - s.gun)) <= tolerance:
            a.fire = power
            self.last_fire_model = name
        if age <= 1 and s.tick - self.last_virtual.get(e.id, -100) >= 8:
            self.virtual.append(Virtual(origin, s.tick, power, b, side, e.id, c, aims))
            self.last_virtual[e.id] = s.tick

    def radar(self, s, e, a):
        if s.count == 1 and e and s.tick - e.tick <= 4:
            p, _, _ = self.predict(e, s.tick)
            d = dist(s.p, p)
            off = norm(angle(s.p, p) - s.radar)
            self.last_radar = sign(off) if abs(off) > 0.1 else -self.last_radar
            a.radar = clamp(off + self.last_radar * max(9, math.degrees(math.atan2(44, max(18, d)))), -45, 45)
        else:
            a.radar = 45 * self.last_radar

    def drive(self, p, h, v, wanted, speed):
        off = norm(wanted - h)
        direction = 1
        if abs(off) > 90:
            off = norm(off + 180)
            direction = -1
        rate = 10 - 0.75 * abs(v)
        turn = clamp(off, -rate, rate)
        return turn, speed * direction

    def wall_smooth(self, p, a, side, stick=115):
        stick = min(stick, min(self.w, self.h) * 0.28)
        for _ in range(60):
            if self.wall(project(p, a, stick)) >= 29:
                return a
            a += side * 5
        return angle(p, (self.w / 2, self.h / 2))

    def wave_cost(self, w, p):
        gf = w.gf(p)
        idx = self.model.index(gf)
        bins = self.model.bins(self.model.surf_hist, w.context)
        learned = bins[idx] / max(1, max(bins))
        prior = (
            0.8 * kernel(gf, 0.17)
            + 0.85 * kernel(gf - w.linear_gf, 0.20)
            + 0.14 * kernel(gf + 0.8, 0.20)
            + 0.12
        )
        mix = min(0.87, max(bins) / 5)
        return w.confidence * damage(w.power) * ((1 - mix) * prior + mix * (learned + 0.09))

    def movement(self, s, e, a, deadline=None):
        melee = s.count > 1
        a.mode = "MELEE" if melee else ("DUEL" if e else "SEARCH")
        if s.tick < self.recover_until:
            a.mode = "RECOVER"
        if s.tick >= self.next_flip:
            if self.rng.random() < 0.60:
                self.orbit *= -1
                self.cache = None
            self.next_flip = s.tick + self.rng.randint(15, 32)
        if (
            self.cache
            and (e is not None or self.cache[0] != "orbit")
            and s.tick - self.last_move_tick < 3
            and self.wall(s.p) > 35
            and s.tick >= self.recover_until
        ):
            kind, side, offset, spd = self.cache
            wanted = self.desired(s.p, e, kind, side, offset, 0)
            a.turn, a.speed = self.drive(s.p, s.heading, s.speed, wanted, spd)
            return
        enemies = sorted(
            (x for x in self.enemies.values() if s.tick - x.tick < 40),
            key=lambda x: dist(s.p, x.p),
        )[:8]
        waves = sorted(
            (w for w in self.incoming if w.radius(s.tick) < dist(w.origin, s.p) + 28),
            key=lambda w: (dist(w.origin, s.p) - w.radius(s.tick)) / bullet_speed(w.power),
        )[:4]
        candidates = []
        if e and not melee:
            for side in (self.orbit, -self.orbit):
                for offset in (0, -22, 22):
                    for spd in (8, 5):
                        candidates.append(("orbit", side, offset, spd))
                candidates.append(("orbit", side, 0, 0))
        else:
            for off in range(0, 360, 30):
                candidates.append(("fixed", self.orbit, off, 8))
            if e:
                for side in (1, -1):
                    candidates.append(("orbit", side, 0, 8))
        best = None
        best_cost = float("inf")
        horizon = 38 if waves and not melee else 24
        wdata = []
        for w in waves:
            bins = self.model.bins(self.model.surf_hist, w.context)
            peak = max(bins)
            mix = min(0.87, peak / 5)
            wdata.append((w, bins, max(1, peak), mix))
        for choice in candidates:
            if best is not None and deadline is not None and time.perf_counter() >= deadline:
                break
            kind, side, off, spd = choice
            p = s.p
            h = s.heading
            v = s.speed
            cost = 0.0
            crossed = set()
            if choice == self.last_move:
                cost -= 0.18
            if kind == "orbit" and side != self.orbit:
                cost += 0.30
            if spd == 0:
                cost += 2.5 if not waves else 0.9
            elif spd < 8:
                cost += 0.4 if not waves else 0.12
            for i in range(1, horizon + 1):
                desired = self.desired(p, e, kind, side, off, i)
                t, g = self.drive(p, h, v, desired, spd)
                h += t
                v = next_speed(v, g)
                raw = project(p, h, v)
                p = self.bound(raw)
                wall = self.wall(p)
                if raw != p:
                    cost += 35
                    v = 0
                if i % 4 == 0:
                    cost += self.params["wall_weight"] * (65 / max(10, wall - 12)) ** 2
                    if e and not melee:
                        d = dist(p, e.p)
                        preferred = 260 if s.energy >= e.energy - 15 else 340
                        cost += 0.035 * ((d - preferred) / 100) ** 2 + 1.8 * (max(0, 120 - d) / 100) ** 2
                    if melee:
                        for en in enemies:
                            d = dist(p, en.p)
                            urgency = 1 / (1 + 0.06 * (s.tick - en.tick))
                            cost += urgency * self.params["melee_repulsion"] * (190 / max(36, d)) ** 2
                        central = dist(p, (self.w / 2, self.h / 2)) / max(1, min(self.w, self.h) / 2)
                        cost += self.params["center_weight"] * max(0, 1 - central) ** 2
                for j, (w, bins, peak, mix) in enumerate(wdata):
                    if j in crossed:
                        continue
                    if w.radius(s.tick + i) >= dist(w.origin, p) - 12:
                        crossed.add(j)
                        gf = w.gf(p)
                        idx = self.model.index(gf)
                        prior = (
                            0.8 * kernel(gf, 0.17)
                            + 0.85 * kernel(gf - w.linear_gf, 0.20)
                            + 0.14 * kernel(gf + 0.8, 0.20)
                            + 0.12
                        )
                        danger = (1 - mix) * prior + mix * (bins[idx] / peak + 0.09)
                        cost += self.params["wave_weight"] * w.confidence * damage(w.power) * danger / (1 + 0.035 * i)
            for j, (w, bins, peak, mix) in enumerate(wdata):
                if j not in crossed:
                    cost += 0.12 * self.params["wave_weight"] * self.wave_cost(w, p)
            if abs(v) < 2:
                cost += 0.3
            if spd > 0 and abs(s.speed) > 2:
                first_angle = self.desired(s.p, e, kind, side, off, 0)
                _, first_goal = self.drive(s.p, s.heading, s.speed, first_angle, spd)
                if first_goal * s.speed < 0:
                    cost += 0.26 if waves else 0.65
            if cost < best_cost:
                best_cost = cost
                best = choice
        self.cache = best
        self.last_move = best
        self.last_move_tick = s.tick
        kind, side, off, spd = best
        wanted = self.desired(s.p, e, kind, side, off, 0)
        a.turn, a.speed = self.drive(s.p, s.heading, s.speed, wanted, spd)

    def desired(self, p, e, kind, side, off, future):
        if kind == "fixed":
            desired = off
            if self.wall(project(p, desired, 95)) < 40:
                desired = self.wall_smooth(p, desired, side, 95)
            return desired
        q = self.bound(project(e.p, e.heading, e.speed * min(8, future)))
        b = angle(p, q)
        d = dist(p, q)
        radial = clamp((d - self.params["orbit_distance"]) / 5, -45, 45)
        desired = b + side * (90 - radial + off)
        return self.wall_smooth(p, desired, side)

    def collision(self, t):
        self.cache = None
        self.orbit *= -1
        self.next_flip = t + 17
        self.recover_until = t + 5

    def step(self, s, budget_ms=None):
        self.observe_self(s)
        self.incoming = [
            w for w in self.incoming if w.radius(s.tick) <= dist(w.origin, s.p) + 80 and s.tick - w.tick < 180
        ][-48:]
        self.virtual = [w for w in self.virtual if s.tick - w.tick < 160][-120:]
        self.corrections = defaultdict(
            list,
            {id: [(t, d) for t, d in v if t >= s.tick - 45] for id, v in self.corrections.items() if v},
        )
        if s.count != self.last_count:
            self.cache = None
            self.last_count = s.count
        e = self.choose_target(s)
        a = Action()
        self.radar(s, e, a)
        self.gun(s, e, a)
        deadline = None if budget_ms is None else time.perf_counter() + max(0.1, budget_ms) / 1000
        self.movement(s, e, a, deadline)
        return a
