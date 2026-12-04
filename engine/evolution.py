from heapq import nsmallest

from brain import *

EVO_DEFAULTS = dict(
    DEFAULT_PARAMS,
    gun_explore=0.10,
    knn_weight=1.0,
    aggression=1.0,
    risk_distance=1.0,
    mobility=0.23,
    reversal=0.28,
    wave_horizon=48.0,
    radar_lock=2.0,
)

LIMITS = dict(
    PARAM_LIMITS,
    gun_explore=(0.0, 0.3),
    knn_weight=(0.5, 1.6),
    aggression=(0.65, 1.45),
    risk_distance=(0.6, 1.8),
    mobility=(0.08, 0.8),
    reversal=(0.08, 0.85),
    wave_horizon=(30.0, 60.0),
    radar_lock=(0.0, 4.0),
)

DEFAULT_PROFILES = {
    "duel": dict(EVO_DEFAULTS, orbit_distance=265.0, wave_weight=1.35),
    "melee": dict(EVO_DEFAULTS, melee_power=2.65, orbit_distance=280.0, wave_weight=0.95),
}


def profile_config(data=None):
    data = data or {}
    out = {}
    if not isinstance(data, dict) or set(data) - {"duel", "melee"}:
        raise ValueError("Expected duel/melee profiles")
    for mode, default in DEFAULT_PROFILES.items():
        out[mode] = default.copy()
        for k, v in data.get(mode, {}).items():
            if (
                k not in LIMITS
                or isinstance(v, bool)
                or not isinstance(v, (float, int))
                or not math.isfinite(v)
                or not LIMITS[k][0] <= v <= LIMITS[k][1]
            ):
                raise ValueError(f"Invalid {mode}.{k}: {v}")
            out[mode][k] = float(v)
    return out


class Neighbors:
    def __init__(self, capacity=512):
        self.data = defaultdict(lambda: deque(maxlen=capacity))

    def add(self, key, features, gf, weight=1.0):
        self.data[key].append((tuple(features), clamp(gf, -1.25, 1.25), weight))

    def density(self, key, features, k=28):
        samples = self.data.get(key, ())
        if len(samples) < 8:
            return None
        weights = (2.0, 1.8, 1.1, 1.3, 0.8, 0.8, 0.55, 0.8)

        def distance(row):
            return sum(w * (a - b) ** 2 for w, a, b in zip(weights, features, row[0]))

        near = nsmallest(min(k, len(samples)), ((distance(r), i, r) for i, r in enumerate(samples)))
        bins = [0.0] * 31
        total = 0.0
        for d, _, (_, gf, weight) in near:
            wt = weight / (0.045 + d)
            total += wt
            center = (gf + 1) * 15
            for j in range(31):
                bins[j] += wt * kernel(j - center, 1.25)
        return [v / max(total, 1e-9) for v in bins], len(samples)


class EvolutionModel(Model):
    def __init__(self):
        super().__init__()
        self.knn = Neighbors()
        self.surf_knn = Neighbors(384)
        self.gun_scores = defaultdict(
            lambda: {
                "direct": [0.22, 1.0],
                "linear": [0.43, 1.0],
                "circular": [0.40, 1.0],
                "pattern": [0.40, 1.0],
                "guess": [0.33, 1.0],
                "knn": [0.34, 1.0],
            }
        )


class EvolutionBrain(Brain):
    def __init__(self, w, h, cooling=0.1, model=None, seed=None, profiles=None):
        super().__init__(w, h, cooling, model if model is not None else EvolutionModel(), seed)
        self.profiles = profile_config(profiles)
        self.mode = "duel"
        self.params = self.profiles[self.mode]
        self.virtual_features = {}
        self.wave_features = {}
        self.surf_cache = {}
        self.knn_cache = {}
        self.current_features = None
        self.aim_cache = None

    def context(self, id, d, lat, wall):
        return super().context(id, d, lat, wall) + (self.mode,)

    def features(self, source, p, heading, speed, accel, turn, power, side):
        bearing = angle(source, p)
        rel = math.radians(heading - bearing)
        return (
            clamp(dist(source, p) / math.hypot(self.w, self.h), 0, 1),
            clamp(speed * math.sin(rel) * side / 8, -1, 1),
            clamp(speed * math.cos(rel) / 8, -1, 1),
            clamp(self.wall(p) / 160, 0, 1),
            clamp(accel / 2, -1, 1),
            clamp(turn / 10 * side, -1, 1),
            power / 3,
            1.0 if self.mode == "melee" else 0.0,
        )

    def observe_self(self, s):
        mode = "melee" if s.count > 1 else "duel"
        if mode != self.mode:
            self.mode = mode
            self.params = self.profiles[mode]
            self.cache = None
            self.aim_cache = None
        super().observe_self(s)

    def scan(self, q, s):
        n = len(self.incoming)
        super().scan(q, s)
        if len(self.incoming) > n:
            w = self.incoming[-1]
            own = self.positions.get(w.tick, s)
            prev = self.positions.get(w.tick - 1, own)
            features = self.features(
                w.origin,
                own.p,
                own.heading,
                own.speed,
                own.speed - prev.speed,
                norm(own.heading - prev.heading),
                w.power,
                w.side,
            )
            self.wave_features[id(w)] = (self.mode, features)

    def resolve_virtual(self, e, prev):
        if prev and 0 < e.tick - prev.tick <= 8:
            for w in self.virtual:
                if w.id != e.id:
                    continue
                old = dist(w.origin, prev.p) - (prev.tick - w.tick) * bullet_speed(w.power)
                new = dist(w.origin, e.p) - (e.tick - w.tick) * bullet_speed(w.power)
                f = self.virtual_features.get((w.id, w.tick))
                if f and old > 0 >= new:
                    ratio = clamp(old / max(0.001, old - new), 0, 1)
                    p = (prev.x + (e.x - prev.x) * ratio, prev.y + (e.y - prev.y) * ratio)
                    gf = norm(angle(w.origin, p) - w.bearing) * w.side / mea(w.power)
                    self.model.knn.add((w.id, f[0]), f[1], gf, 1 / (e.tick - prev.tick) ** 0.5)
                    self.model.stats["knn_samples"] += 1
        super().resolve_virtual(e, prev)

    def hit(self, id_, power, xy, direction, t):
        candidates = [w for w in self.incoming if w.id == id_ and abs(w.power - power) < 0.16]
        if candidates:
            w = min(candidates, key=lambda w: abs(w.radius(t) - dist(w.origin, xy)))
            f = self.wave_features.get(id(w))
            err = abs(w.radius(t) - dist(w.origin, xy))
            if f and err < 36 and abs(norm(angle(w.origin, xy) - direction)) < 12:
                self.model.surf_knn.add((id_, f[0]), f[1], w.gf(xy), w.confidence)
                self.model.stats["surf_samples"] += 1
        super().hit(id_, power, xy, direction, t)
        self.cache = None

    def aims(self, s, e, p, origin):
        aims, b, side, c = super().aims(s, e, p, origin)
        pos, h, v = self.predict(e, s.tick)
        features = self.features(origin, pos, h, v, e.accel, e.turn, p, side)
        self.current_features = (self.mode, features)
        key = (e.id, self.mode)
        cached = self.knn_cache.get(key)
        if cached and s.tick - cached[0] <= 2 and sum(abs(a - b) for a, b in zip(features, cached[1])) < 0.15:
            density = cached[2]
        else:
            density = self.model.knn.density(key, features)
            self.knn_cache[key] = (s.tick, features, density)
        if density:
            bins, _ = density
            i = max(range(31), key=lambda i: bins[i])
            aim = b + side * (i / 15 - 1) * mea(p)
            possible = [
                j
                for j in range(31)
                if self.wall(project(origin, b + side * (j / 15 - 1) * mea(p), dist(origin, pos))) >= 5
            ]
            if possible:
                i = max(possible, key=lambda j: bins[j])
                aim = b + side * (i / 15 - 1) * mea(p)
            aims["knn"] = aim
        return aims, b, side, c

    def choose_target(self, s):
        if s.count <= 1:
            return super().choose_target(s)
        enemies = [e for e in self.enemies.values() if s.tick - e.tick <= 24]
        if not enemies:
            return super().choose_target(s)

        def priority(e):
            d = dist(s.p, e.p)
            age = s.tick - e.tick
            return (
                d
                + age * 19
                + min(e.energy, 100) * 0.75
                + abs(norm(angle(s.p, e.p) - s.gun)) * 0.65
                - (85 if e.id == self.target else 0)
                - (75 if e.energy < 18 else 0)
            )

        e = min(enemies, key=priority)
        if self.target != e.id:
            self.cache = None
            self.aim_cache = None
        self.target = e.id
        return e

    def gun(self, s, e, a):
        if not e or s.energy <= 0.2:
            return
        age = s.tick - e.tick
        d = dist(s.p, e.p)
        pr = self.params
        cap = min(
            3.0,
            pr["melee_power"] if self.mode == "melee" else 3.0,
            max(0.1, lethal(e.energy) + 0.04),
            s.energy - 0.15,
        )
        if s.energy < 23:
            cap = min(cap, max(0.35, s.energy / 10))
        if cap < 0.1:
            return
        nominal = clamp(pr["power_scale"] / max(100, d), 0.65, 3.0)
        lateral = abs(e.speed * math.sin(math.radians(e.heading - angle(s.p, e.p))))
        movement = 0.2 + lateral / 8 + 0.6 * abs(e.turn) / 10

        def utility(p):
            flight = d / bullet_speed(p)
            prob = clamp(0.93 / (1 + movement * flight / 35), 0.09, 0.95)
            gain = prob * (min(e.energy, damage(p)) + 0.5 * 3 * p) - 0.54 * p
            return gain / (1 + p / 5) - 0.09 * (p - nominal) ** 2

        p = max({min(cap, x) for x in (0.7, 1.2, 1.8, 2.4, 3.0, nominal)}, key=utility)
        p = clamp(p * pr["aggression"], 0.1, cap)
        if self.aim_cache and self.aim_cache[0] == e.id and s.tick - self.aim_cache[1] == 1 and s.heat > self.cooling * 3:
            aim = self.aim_cache[2]
            a.gun = clamp(norm(aim - s.gun), -20, 20)
            return
        aims, b, side, c = self.aims(s, e, p, s.p)

        def quality(name):
            value = self.gun_score(c, name)
            n = self.model.gun_scores[c][name][1]
            if name == "direct" and abs(e.speed) < 0.2:
                value += 0.25
            if name == "linear" and abs(e.turn) < 0.35:
                value += 0.06
            if name == "circular" and abs(e.turn) > 0.4:
                value += 0.07
            if name == "knn":
                value += 0.045 * pr["knn_weight"]
            return value + pr["gun_explore"] / math.sqrt(max(1, n))

        name = max(aims, key=quality)
        aim = aims[name]
        self.aim_cache = (e.id, s.tick, aim)
        a.model = name
        a.gun = clamp(norm(aim - s.gun), -20, 20)
        tolerance = clamp(math.degrees(math.atan2(13, max(20, d))), 0.7, 12.0)
        if age <= (2 if self.mode == "duel" else (3 if d < 220 else 5)) and s.heat <= 1e-6 and abs(norm(aim - s.gun)) <= tolerance:
            a.fire = p
            self.last_fire_model = name
        if age <= 1 and s.tick - self.last_virtual.get(e.id, -100) >= 7:
            self.virtual.append(Virtual(s.p, s.tick, p, b, side, e.id, c, aims))
            self.last_virtual[e.id] = s.tick
            self.virtual_features[(e.id, s.tick)] = self.current_features

    def radar(self, s, e, a):
        super().radar(s, e, a)
        if (
            s.count > 1
            and e
            and self.params["radar_lock"] >= 1
            and s.heat <= self.cooling * 2
            and s.tick % 18 < int(self.params["radar_lock"])
            and s.tick - e.tick <= 3
        ):
            off = norm(angle(s.p, self.predict(e, s.tick)[0]) - s.radar)
            a.radar = clamp(off + sign(off) * 12, -45, 45)

    def danger_curve(self, w):
        cached = self.surf_cache.get(id(w))
        if cached:
            return cached
        bins = self.model.bins(self.model.surf_hist, w.context)
        peak = max(bins)
        mix = min(0.80, peak / 6)
        f = self.wave_features.get(id(w))
        kd = self.model.surf_knn.density((w.id, f[0]), f[1]) if f else None
        prior = [0.75 * kernel(j / 15 - 1, 0.17) + 0.8 * kernel(j / 15 - 1 - w.linear_gf, 0.20) + 0.13 for j in range(31)]
        curve = [(1 - mix) * a + mix * (b / max(1, peak) + 0.1) for a, b in zip(prior, bins)]
        if kd:
            v, n = kd
            frac = min(0.8, n / 45)
            mx = max(0.001, max(v))
            curve = [(1 - frac) * a + frac * (b / mx + 0.08) for a, b in zip(curve, v)]
        self.surf_cache[id(w)] = curve
        return curve

    def movement(self, s, e, a, deadline=None):
        melee = self.mode == "melee"
        a.mode = "MELEE" if melee else ("DUEL" if e else "SEARCH")
        if s.tick < self.recover_until:
            a.mode = "RECOVER"
        if s.tick >= self.next_flip:
            if self.rng.random() < 0.5:
                self.orbit *= -1
                self.cache = None
            self.next_flip = s.tick + self.rng.randint(20, 50)
        pr = self.params
        if (
            self.cache
            and s.tick - self.last_move_tick < (2 if self.incoming else 4)
            and self.wall(s.p) > 46
            and s.tick >= self.recover_until
        ):
            kind, side, off, spd = self.cache
            if e or kind == "fixed":
                a.turn, a.speed = self.drive(s.p, s.heading, s.speed, self.desired(s.p, e, kind, side, off, 0), spd)
                return
        waves = sorted(
            (w for w in self.incoming if -22 < dist(w.origin, s.p) - w.radius(s.tick)),
            key=lambda w: (dist(w.origin, s.p) - w.radius(s.tick)) / bullet_speed(w.power),
        )[:4]
        wdata = [(w, self.danger_curve(w), bullet_speed(w.power), w.radius(s.tick)) for w in waves]
        enemies = sorted(
            (en for en in self.enemies.values() if s.tick - en.tick < 30),
            key=lambda en: dist(s.p, en.p),
        )[:7]
        if e and not melee:
            choices = [
                ("orbit", side, off, spd)
                for off, spd in [(0, 8), (0, 4), (25, 8), (-25, 8), (0, 0)]
                for side in (self.orbit, -self.orbit)
            ]
        else:
            base = angle(e.p, s.p) if e else s.heading
            choices = [
                ("fixed", self.orbit, (base + off) % 360, 8)
                for off in (0, 180, 90, -90, 45, -45, 135, -135, 22, -22, 158, -158)
            ]
            if e:
                choices[:0] = [("orbit", side, 0, 8) for side in (self.orbit, -self.orbit)]
        if self.last_move and self.last_move in choices:
            choices.remove(self.last_move)
            choices.insert(0, self.last_move)
        horizon = int(pr["wave_horizon"]) if waves and not melee else (26 if melee else 25)
        if waves and not melee:
            horizon = min(
                horizon,
                max(22, int((dist(waves[0].origin, s.p) - waves[0].radius(s.tick)) / bullet_speed(waves[0].power)) + 12),
            )
        best = choices[0]
        best_cost = float("inf")
        for choice in choices:
            if best_cost < float("inf") and deadline is not None and time.perf_counter() >= deadline:
                break
            kind, side, off, spd = choice
            p = s.p
            h = s.heading
            v = s.speed
            crossed = set()
            cost = 0.0
            if choice == self.last_move:
                cost -= 0.13
            if not spd:
                cost += pr["mobility"] * (4 if waves else 12)
            first = self.desired(p, e, kind, side, off, 0)
            _, goal = self.drive(p, h, v, first, spd)
            if v * goal < 0:
                cost += pr["reversal"] * (0.55 if waves else 1.4)
            for i in range(1, horizon + 1):
                wanted = self.desired(p, e, kind, side, off, i)
                t, g = self.drive(p, h, v, wanted, spd)
                h += t
                v = next_speed(v, g)
                raw = project(p, h, v)
                p = self.bound(raw)
                margin = self.wall(p)
                if raw != p:
                    cost += 48
                    v = 0
                if i % 5 == 0:
                    cost += pr["wall_weight"] * (65 / max(8, margin - 12)) ** 2
                    cost += pr["mobility"] * (1 - abs(v) / 8) ** 2
                    for en in enemies:
                        q = self.bound(project(en.p, en.heading, en.speed * min(12, i + s.tick - en.tick)))
                        d = dist(p, q)
                        if melee:
                            cost += pr["melee_repulsion"] * (180 / max(35, d)) ** 2 / (1 + 0.055 * (s.tick - en.tick))
                            alignment = abs(math.cos(math.radians(h - angle(q, p))))
                            cost += 0.12 * alignment * (180 / max(90, d))
                        elif e and en.id == e.id:
                            cost += (
                                0.045 * pr["risk_distance"] * ((d - pr["orbit_distance"]) / 100) ** 2
                                + 2 * (max(0, 95 - d) / 100) ** 2
                            )
                        if d < 45:
                            cost += 3
                    if melee:
                        cost += (
                            pr["center_weight"]
                            * max(0, 1 - dist(p, (self.w / 2, self.h / 2)) / max(1, min(self.w, self.h) / 2)) ** 2
                        )
                for j, (w, curve, bs, r0) in enumerate(wdata):
                    if j in crossed:
                        continue
                    d = dist(w.origin, p)
                    if r0 + i * bs >= d - 15:
                        crossed.add(j)
                        gf = w.gf(p)
                        center = (clamp(gf, -1.0, 1.0) + 1) * 15
                        width = max(0.55, math.degrees(math.atan2(18, max(20, d))) / mea(w.power) * 15)
                        lo = max(0, int(center - width))
                        hi = min(30, int(center + width) + 1)
                        danger = sum(curve[lo : hi + 1]) / max(1, hi - lo + 1)
                        cost += pr["wave_weight"] * w.confidence * damage(w.power) * danger / (1 + 0.02 * i)
            for j, (w, curve, bs, r0) in enumerate(wdata):
                if j not in crossed:
                    cost += 0.32 * pr["wave_weight"] * w.confidence * damage(w.power) * curve[self.model.index(w.gf(p))]
            if cost < best_cost:
                best_cost = cost
                best = choice
        self.cache = best
        self.last_move = best
        self.last_move_tick = s.tick
        kind, side, off, spd = best
        a.turn, a.speed = self.drive(s.p, s.heading, s.speed, self.desired(s.p, e, kind, side, off, 0), spd)

    def step(self, s, budget_ms=None):
        now = time.perf_counter()
        self.observe_self(s)
        self.incoming = [
            w for w in self.incoming if w.radius(s.tick) <= dist(w.origin, s.p) + 80 and s.tick - w.tick < 180
        ][-48:]
        self.virtual = [w for w in self.virtual if s.tick - w.tick < 160][-120:]
        keys = {(w.id, w.tick) for w in self.virtual}
        self.virtual_features = {k: v for k, v in self.virtual_features.items() if k in keys}
        active = {id(w) for w in self.incoming}
        self.wave_features = {k: v for k, v in self.wave_features.items() if k in active}
        self.surf_cache = {k: v for k, v in self.surf_cache.items() if k in active}
        self.corrections = defaultdict(
            list,
            {k: [(t, d) for t, d in v if t >= s.tick - 45] for k, v in self.corrections.items() if v},
        )
        if s.count != self.last_count:
            self.cache = None
            self.last_count = s.count
        e = self.choose_target(s)
        a = Action()
        self.radar(s, e, a)
        self.gun(s, e, a)
        deadline = None if budget_ms is None else now + max(0.1, budget_ms) / 1000
        self.movement(s, e, a, deadline)
        return a
