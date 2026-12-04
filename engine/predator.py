from dataclasses import dataclass

from evolution import *

FLAGS = {
    "Performance": {"fast"},
    "Assassin": {"fast", "react"},
    "Phantom": {"fast", "defense"},
    "Hunter": {"fast", "melee"},
    "Oracle": {"fast", "bandit"},
    "Predator": {"fast", "react", "defense", "melee", "bandit"},
    "ReaperBot": {"fast", "react"},
    "NemesisBot": {"fast", "react", "bandit"},
    "ShadowBot": {"fast", "defense"},
    "HydraBot": {"fast", "melee"},
    "PredatorMirror": {"fast", "react", "defense", "melee", "bandit"},
}


class FastNeighbors(Neighbors):
    table = tuple(tuple(kernel(j - i / 10, 1.25) for j in range(31)) for i in range(-38, 339))

    def density(self, key, features, k=28):
        samples = self.data.get(key, ())
        if len(samples) < 8:
            return None
        a, b, c, d, e, f, g, h = features

        def distance(row):
            x, y, z, u, v, w, q, r = row[0]
            return (
                2 * (a - x) ** 2
                + 1.8 * (b - y) ** 2
                + 1.1 * (c - z) ** 2
                + 1.3 * (d - u) ** 2
                + 0.8 * (e - v) ** 2
                + 0.8 * (f - w) ** 2
                + 0.55 * (g - q) ** 2
                + 0.8 * (h - r) ** 2
            )

        near = nsmallest(min(k, len(samples)), ((distance(row), i, row) for i, row in enumerate(samples)))
        bins = [0.0] * 31
        total = 0.0
        for dd, _, (_, gf, weight) in near:
            wt = weight / (0.045 + dd)
            total += wt
            row = self.table[int(clamp(round((gf + 1) * 150), -38, 338)) + 38]
            for j, val in enumerate(row):
                bins[j] += wt * val
        return [v / max(total, 1e-9) for v in bins], len(samples)


class PredatorModel(EvolutionModel):
    def __init__(self):
        super().__init__()
        self.knn = FastNeighbors()
        self.surf_knn = FastNeighbors(384)
        self.reaction = FastNeighbors(384)
        self.gun_scores = defaultdict(
            lambda: {
                k: [v, 1.0]
                for k, v in [
                    ("direct", 0.22),
                    ("linear", 0.43),
                    ("circular", 0.40),
                    ("pattern", 0.40),
                    ("guess", 0.33),
                    ("knn", 0.34),
                    ("react", 0.34),
                ]
            }
        )
        self.real_rewards = defaultdict(lambda: [1.0, 3.0])
        self.shot_context = {}


@dataclass(slots=True)
class Fired:
    origin: tuple
    tick: int
    power: float
    direction: float
    target: int
    mode: str
    bearing: float
    side: int
    features: tuple
    gun: str


class PredatorBrain(EvolutionBrain):
    def __init__(self, *args, style="Predator", **kwargs):
        super().__init__(*args, **kwargs)
        self.flags = FLAGS[style]
        self.style = style
        self.fired = []
        self.pending_aim = None
        self.active_bullets = []
        self.reaction_cache = {}
        self._shadow_tick = -1
        self._shadow = {}

    def observe_self(self, s):
        super().observe_self(s)
        self._shadow_tick = s.tick
        self.fired = [w for w in self.fired if s.tick - w.tick <= 160]
        live = []
        for b in self.active_bullets:
            x, y = project(b[0], b[2], max(0, s.tick - b[1]) * bullet_speed(b[3]))
            if 0 <= x <= self.w and 0 <= y <= self.h:
                live.append(b)
        self.active_bullets = live[-32:]

    def aims(self, s, e, p, origin):
        aims, b, side, c = super().aims(s, e, p, origin)
        if "react" in self.flags and self.current_features:
            key = (e.id, self.mode)
            f = self.current_features[1]
            old = self.reaction_cache.get(key)
            if old and s.tick - old[0] <= 2 and sum(abs(a - b) for a, b in zip(f, old[1])) < 0.15:
                kd = old[2]
            else:
                kd = self.model.reaction.density(key, f, 20)
                self.reaction_cache[key] = (s.tick, f, kd)
            if kd:
                bins, _ = kd
                dd = dist(origin, e.p)
                possible = [
                    i
                    for i in range(31)
                    if self.wall(project(origin, b + side * (i / 15 - 1) * mea(p), dd)) >= 14
                ]
                if possible:
                    aims["react"] = b + side * (max(possible, key=lambda i: bins[i]) / 15 - 1) * mea(p)
        self.pending_aim = (e.id, self.mode, b, side, self.current_features[1], c)
        return aims, b, side, c

    def gun_score(self, context, name):
        base = super().gun_score(context, name)
        if "bandit" not in self.flags:
            return base
        hit, n = self.model.real_rewards[(context, name)]
        return 0.75 * base + 0.25 * hit / n + 0.035 / math.sqrt(n)

    def confirmed_fire(self, origin, tick, power, direction, bullet_id=None):
        if self.pending_aim is None:
            return
        id_, mode, b, side, f, c = self.pending_aim
        if "react" in self.flags:
            self.fired.append(Fired(origin, tick, power, direction, id_, mode, b, side, f, self.last_fire_model))
            self.fired = self.fired[-64:]
        if "defense" in self.flags or isinstance(self, HybridBrain):
            self.active_bullets.append((origin, tick, direction, power, bullet_id))
            self.active_bullets = self.active_bullets[-32:]
        if bullet_id is not None and "bandit" in self.flags:
            self.model.shot_context[bullet_id] = (c, self.last_fire_model)
        if len(self.model.shot_context) > 256:
            self.model.shot_context.pop(next(iter(self.model.shot_context)))
        self.surf_cache.clear()

    def bullet_result(self, bullet_id, hit):
        if bullet_id is None:
            return
        record = self.model.shot_context.pop(bullet_id, None)
        if record:
            pair = self.model.real_rewards[record]
            pair[0] = 0.985 * pair[0] + int(hit)
            pair[1] = 0.985 * pair[1] + 1
        self.active_bullets = [b for b in self.active_bullets if b[4] != bullet_id]
        self.surf_cache.clear()

    def resolve_virtual(self, e, prev):
        if "react" in self.flags and prev and 0 < e.tick - prev.tick <= 8:
            keep = []
            for w in self.fired:
                if e.tick - w.tick > 160:
                    continue
                if w.target != e.id:
                    keep.append(w)
                    continue
                old = dist(w.origin, prev.p) - (prev.tick - w.tick) * bullet_speed(w.power)
                new = dist(w.origin, e.p) - (e.tick - w.tick) * bullet_speed(w.power)
                if new > 0:
                    keep.append(w)
                    continue
                if old > 0:
                    frac = clamp(old / max(1e-6, old - new), 0, 1)
                    xy = (prev.x + (e.x - prev.x) * frac, prev.y + (e.y - prev.y) * frac)
                    gf = norm(angle(w.origin, xy) - w.bearing) * w.side / mea(w.power)
                    self.model.reaction.add(
                        (w.target, w.mode), w.features, gf, 1 / math.sqrt(e.tick - prev.tick)
                    )
                    self.model.stats["reaction_samples"] += 1
            self.fired = keep
        super().resolve_virtual(e, prev)

    def danger_curve(self, w):
        curve = super().danger_curve(w)
        if "defense" not in self.flags or not self.active_bullets:
            return curve
        key = (id(w), self._shadow_tick)
        if key in self._shadow:
            return self._shadow[key]
        if len(self._shadow) > 80:
            self._shadow.clear()
        out = curve.copy()
        now = self._shadow_tick
        bs = bullet_speed(w.power)
        for origin, tick, ang, power, _ in self.active_bullets[-12:]:
            prev = None
            for t in range(max(now, tick + 1, w.tick + 1), now + 41, 2):
                q = project(origin, ang, (t - tick) * bullet_speed(power))
                if not (0 <= q[0] <= self.w and 0 <= q[1] <= self.h):
                    break
                delta = dist(w.origin, q) - (t - w.tick) * bs
                if prev is not None and prev[0] * delta <= 0:
                    gf = w.gf(q)
                    idx = self.model.index(gf)
                    for j in range(max(0, idx - 1), min(31, idx + 2)):
                        out[j] *= 0.72
                    self.model.stats["shadow_predictions"] += 1
                    break
                prev = (delta, q)
        self._shadow[key] = out
        return out

    def movement(self, s, e, a, deadline=None):
        advanced = ("defense" in self.flags and bool(self.incoming)) or ("melee" in self.flags and s.count > 1)
        if not advanced:
            return super().movement(s, e, a, deadline)
        a.mode = "MELEE" if s.count > 1 else ("DUEL" if e else "SEARCH")
        pr = self.params
        enemies = [n for n in self.enemies.values() if s.tick - n.tick < 25]
        anchor = angle(s.p, e.p) if e else s.heading
        controls = [(anchor + offset, 8) for offset in (90, -90, 130, -130, 45, -45, 180, 0)]
        if s.count <= 1:
            controls.extend([(anchor + 90, 3), (anchor - 90, 3)])
        waves = sorted(
            (w for w in self.incoming if dist(w.origin, s.p) - w.radius(s.tick) > -20),
            key=lambda w: (dist(w.origin, s.p) - w.radius(s.tick)) / bullet_speed(w.power),
        )[:5]
        wdata = [(w, self.danger_curve(w), bullet_speed(w.power)) for w in waves]
        horizon = 12
        center = (self.w / 2, self.h / 2)

        def expand(node, control, start, length):
            p, h, v, cost, crossed, first = node
            crossed = set(crossed)
            first = first or control
            wanted, spd = control
            for i in range(start + 1, start + length + 1):
                safe = (
                    self.wall_smooth(p, wanted, sign(norm(wanted - h)), 85)
                    if self.wall(project(p, wanted, 85)) < 30
                    else wanted
                )
                turn, goal = self.drive(p, h, v, safe, spd)
                h += turn
                v = next_speed(v, goal)
                raw = project(p, h, v)
                p = self.bound(raw)
                if raw != p:
                    cost += 45
                    v = 0
                if i % 4 == 0:
                    cost += pr["wall_weight"] * (65 / max(8, self.wall(p) - 12)) ** 2 + 0.1 * (1 - abs(v) / 8) ** 2
                    for n in enemies:
                        q = self.bound(project(n.p, n.heading, n.speed * min(12, i + s.tick - n.tick)))
                        d = dist(p, q)
                        if s.count > 1:
                            cost += pr["melee_repulsion"] * (160 / max(32, d)) ** 2 / (1 + 0.07 * (s.tick - n.tick))
                            cost += 0.22 * abs(math.cos(math.radians(h - angle(q, p)))) * (170 / max(80, d))
                        elif e and n.id == e.id:
                            cost += 0.08 * ((d - pr["orbit_distance"]) / 100) ** 2
                        if d < 48:
                            cost += 4
                    if s.count > 1:
                        cost += pr["center_weight"] * max(0, 1 - dist(p, center) / (min(self.w, self.h) / 2)) ** 2
                for j, (w, curve, bs) in enumerate(wdata):
                    if j in crossed:
                        continue
                    if w.radius(s.tick) + i * bs >= dist(w.origin, p) - 18:
                        crossed.add(j)
                        idx = self.model.index(w.gf(p))
                        lo = max(0, idx - 1)
                        hi = min(31, idx + 2)
                        cost += (
                            pr["wave_weight"]
                            * w.confidence
                            * damage(w.power)
                            * sum(curve[lo:hi])
                            / (hi - lo)
                            / (1 + 0.02 * i)
                        )
            return p, h, v, cost, crossed, first

        def rank(node):
            p, _, _, cost, crossed, _ = node
            return cost + sum(
                0.25 * pr["wave_weight"] * w.confidence * damage(w.power) * curve[self.model.index(w.gf(p))]
                for j, (w, curve, _) in enumerate(wdata)
                if j not in crossed
            )

        root = (s.p, s.heading, s.speed, 0.0, set(), None)
        beam = []
        for control in controls:
            if beam and deadline is not None and time.perf_counter() >= deadline:
                break
            beam.append(expand(root, control, 0, horizon))
        beam = sorted(beam, key=rank)[:3]
        best = beam[0]
        second = []
        for node in beam:
            for control in (node[-1], (node[-1][0] + 90, 8), (node[-1][0] - 90, 8), (node[-1][0] + 180, 8)):
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                second.append(expand(node, control, horizon, horizon))
        if second:
            best = min(second, key=rank)
        wanted, spd = best[-1]
        wanted = self.wall_smooth(s.p, wanted, sign(norm(wanted - s.heading)), 85)
        a.turn, a.speed = self.drive(s.p, s.heading, s.speed, wanted, spd)
        self.model.stats["beam_decisions"] += 1


CHAMPION_PROFILES = {
    "duel": {
        "power_scale": 602.1226575388833,
        "melee_power": 2.65,
        "orbit_distance": 245.1060685697047,
        "wall_weight": 0.23285820039030644,
        "wave_weight": 1.4328228216553895,
        "melee_repulsion": 0.3,
        "center_weight": 0.16,
        "gun_explore": 0.08958422120862095,
        "knn_weight": 1.0,
        "aggression": 0.9035629972439793,
        "risk_distance": 0.8357005487172393,
        "mobility": 0.19068808971212747,
        "reversal": 0.3467581455906786,
        "wave_horizon": 46.7021728776606,
        "radar_lock": 2.0,
    },
    "melee": {
        "power_scale": 692.5588520673101,
        "melee_power": 1.3111508856048872,
        "orbit_distance": 256.81295238393653,
        "wall_weight": 0.09764734192955263,
        "wave_weight": 1.674346565753886,
        "melee_repulsion": 0.7877056485991673,
        "center_weight": 0.36397969503014693,
        "gun_explore": 0.15447876603958416,
        "knn_weight": 1.1471027858607346,
        "aggression": 1.106898753507153,
        "risk_distance": 1.0,
        "mobility": 0.13236881379455756,
        "reversal": 0.4597346219547752,
        "wave_horizon": 48.0,
        "radar_lock": 2.424147662600425,
    },
}

OPPONENT_EDITS = {
    "ReaperBot": {"aggression": 1.18, "orbit_distance": 220},
    "NemesisBot": {"gun_explore": 0.22, "knn_weight": 1.55},
    "ShadowBot": {"wave_weight": 2.25, "orbit_distance": 310},
    "HydraBot": {"melee_power": 2.3, "melee_repulsion": 0.65, "center_weight": 0.3},
    "PredatorMirror": {},
}


def predator_profiles(style, profiles=None):
    result = profile_config(profiles or CHAMPION_PROFILES)
    for mode in result:
        result[mode].update(OPPONENT_EDITS.get(style, {}))
    return profile_config(result)


class HybridBrain(PredatorBrain):
    def __init__(self, *args, profiles=None, **kwargs):
        conf = profiles or {
            "duel": CHAMPION_PROFILES["duel"],
            "melee": CHAMPION_PROFILES["melee"],
            "styles": {"duel": "Predator", "melee": "Predator"},
        }
        self.mode_styles = conf["styles"].copy()
        valid = ("Performance", "Assassin", "Phantom", "Hunter", "Oracle", "Predator")
        if set(self.mode_styles) != {"duel", "melee"} or any(v not in valid for v in self.mode_styles.values()):
            raise ValueError("Invalid hybrid styles")
        super().__init__(
            *args,
            profiles={m: conf[m] for m in ("duel", "melee")},
            style=self.mode_styles["duel"],
            **kwargs,
        )

    def observe_self(self, s):
        super().observe_self(s)
        self.flags = FLAGS[self.mode_styles[self.mode]]
