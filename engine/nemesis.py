from collections import defaultdict
from heapq import nsmallest
import math
import time

from predator import (
    CHAMPION_PROFILES,
    FastNeighbors,
    PredatorBrain,
    PredatorModel,
    Virtual,
    angle,
    bullet_speed,
    clamp,
    damage,
    dist,
    kernel,
    lethal,
    next_speed,
    norm,
    project,
    sign,
)

try:
    import numpy as np
except ImportError:
    np = None

FEATURE_WEIGHTS = (2.0, 1.8, 1.1, 1.3, 0.8, 0.8, 0.55, 0.8)


class VectorNeighbors(FastNeighbors):
    def __init__(self, capacity=512, weights=FEATURE_WEIGHTS):
        super().__init__(capacity)
        self.weights = tuple(weights)
        self._cache = {}

    def add(self, key, features, gf, weight=1.0):
        super().add(key, features, gf, weight)
        self._cache.pop(key, None)

    def density(self, key, features, k=28):
        samples = self.data.get(key, ())
        if len(samples) < 8:
            return None
        if np is None or len(samples) < 48:
            def dd(row):
                return sum(w * (x - y) ** 2 for w, x, y in zip(self.weights, features, row[0]))

            near = nsmallest(min(k, len(samples)), ((dd(r), i, r) for i, r in enumerate(samples)))
            bins = [0.0] * 31
            total = 0.0
            for d, _, (_, gf, weight) in near:
                wt = weight / (0.045 + d)
                total += wt
                center = (gf + 1) * 15.0
                for j in range(31):
                    bins[j] += wt * kernel(j - center, 1.25)
            return [x / max(1e-9, total) for x in bins], len(samples)

        cache = self._cache.get(key)
        if cache is None or cache[0] != len(samples):
            feature_matrix = np.asarray([r[0] for r in samples], dtype=np.float64)
            factors = np.asarray([r[1] for r in samples], dtype=np.float64)
            strengths = np.asarray([r[2] for r in samples], dtype=np.float64)
            cache = (len(samples), feature_matrix, factors, strengths)
            self._cache[key] = cache
        _, xs, gfs, weights = cache
        q = np.asarray(features, dtype=np.float64)
        ds = np.sum((xs - q) ** 2 * np.asarray(self.weights), axis=1)
        idx = np.argsort(ds, kind="stable")[: min(k, len(samples))]
        contribution = weights[idx] / (0.045 + ds[idx])
        total = float(contribution.sum())
        center = (gfs[idx] + 1) * 15
        d = (np.arange(31, dtype=np.float64)[None, :] - center[:, None]) / 1.25
        bins = (contribution[:, None] / (1.0 + d * d)).sum(axis=0) / max(1e-9, total)
        return bins.tolist(), len(samples)


NEMESIS_FLAGS = {
    "NemesisFast": {"vector"},
    "NemesisAim": {"vector", "aim", "react", "bandit"},
    "NemesisDefense": {"vector", "beam", "defense"},
    "NemesisMelee": {"vector", "beam", "melee"},
    "NemesisFull": {"vector", "aim", "react", "bandit", "beam", "defense", "melee"},
}


class NemesisModel(PredatorModel):
    def __init__(self):
        super().__init__()
        self.knn = VectorNeighbors()
        self.surf_knn = VectorNeighbors(384)
        self.reaction = VectorNeighbors(384)
        self.power_stats = defaultdict(lambda: [0.0, 0.0])
        self.arm_stats = defaultdict(lambda: [0.0, 0.0])
        self.pending_power = {}


class NemesisBrain(PredatorBrain):
    def __init__(self, *args, style="NemesisFull", **kwargs):
        if style not in NEMESIS_FLAGS:
            raise ValueError(f"Unknown Nemesis style {style}")
        self.nemesis_style = style
        super().__init__(*args, style="Predator", **kwargs)
        self.nemesis_flags = NEMESIS_FLAGS[style].copy()
        self.flags = self._predator_flags()
        self.pending_nemesis_shot = None

    def _predator_flags(self):
        r = set()
        if "react" in self.nemesis_flags:
            r.add("react")
        if "bandit" in self.nemesis_flags:
            r.add("bandit")
        if "defense" in self.nemesis_flags:
            r.add("defense")
        if "melee" in self.nemesis_flags:
            r.add("melee")
        return r

    def _range_bin(self, distance):
        return min(4, int(distance / 170))

    def _power_bin(self, p):
        return min(5, int(p / 0.55))

    @staticmethod
    def probability(prior, hits, trials, weight=20.0):
        return clamp((prior * weight + hits) / (weight + trials), 0.02, 0.98)

    def _power_choice(self, s, e):
        d = dist(s.p, e.p)
        lateral = abs(e.speed * math.sin(math.radians(e.heading - angle(s.p, e.p))))
        turn = min(1.0, abs(e.turn) / 10)
        cap = min(
            3.0,
            self.params["melee_power"] if s.count > 1 else 3.0,
            max(0.1, lethal(e.energy) + 0.04),
            s.energy - 0.15,
        )
        if s.energy < 23:
            cap = min(cap, max(0.35, s.energy / 10))
        if cap < 0.1:
            return None
        nominal = clamp(self.params["power_scale"] / max(100, d), 0.65, 3.0)
        candidates = {min(cap, x) for x in (0.55, 0.85, 1.15, 1.45, 1.85, 2.25, 2.65, 3.0, nominal)}
        candidates = {clamp(p * self.params["aggression"], 0.1, cap) for p in candidates}
        best = None
        bestvalue = -1e20
        for p in candidates:
            flight = d / bullet_speed(p)
            prior = clamp(0.9 / (1.0 + (lateral / 8) * flight / 10 + turn * flight / 18), 0.07, 0.88)
            h, n = self.model.power_stats[(self.mode, self._range_bin(d), self._power_bin(p))]
            chance = self.probability(prior, h, n)
            expected = chance * (min(e.energy, damage(p)) + 1.1 * 3 * p) - 1.05 * p
            expected /= 1.0 + 0.025 * flight + 0.05 * p
            expected -= 0.012 * (p - nominal) ** 2
            if s.count > 1 and s.energy < 40:
                expected -= 0.16 * p
            if expected > bestvalue:
                bestvalue = expected
                best = p
        return best

    def gun_score(self, context, name):
        base = super().gun_score(context, name)
        if "aim" not in self.nemesis_flags:
            return base
        h, n = self.model.arm_stats[(context[-1], self._range_bin(self._last_distance), name)]
        real = self.probability(0.25, h, n, weight=13)
        mix = min(0.42, n / (n + 20.0))
        score = (1 - mix) * base + mix * real
        if name == "react" and self.model.stats.get("reaction_samples", 0) >= 12:
            score += 0.05
        return score

    def gun(self, s, e, a):
        if "aim" not in self.nemesis_flags:
            self.pending_nemesis_shot = None
            return super().gun(s, e, a)
        if not e or s.energy <= 0.2:
            return
        self.pending_nemesis_shot = None
        age = s.tick - e.tick
        d = dist(s.p, e.p)
        self._last_distance = d
        p = self._power_choice(s, e)
        if p is None:
            return
        aims, b, side, c = self.aims(s, e, p, s.p)

        def quality(name):
            v = self.gun_score(c, name)
            if name == "direct" and abs(e.speed) < 0.2:
                v += 0.19
            if name == "linear" and abs(e.turn) < 0.30:
                v += 0.05
            if name == "circular" and abs(e.turn) > 0.4:
                v += 0.05
            if name == "knn":
                v += 0.035 * self.params["knn_weight"]
            n = self.model.gun_scores[c][name][1]
            return v + self.params["gun_explore"] / math.sqrt(max(1, n))

        name = max(aims, key=quality)
        aim = aims[name]
        a.model = name
        a.gun = clamp(norm(aim - s.gun), -20, 20)
        tolerance = clamp(math.degrees(math.atan2(13, max(20, d))), 0.7, 12.0)
        if (
            age <= (2 if self.mode == "duel" else (3 if d < 220 else 5))
            and s.heat <= 1e-6
            and abs(norm(aim - s.gun)) <= tolerance
        ):
            a.fire = p
            self.last_fire_model = name
            self.pending_nemesis_shot = (self.mode, self._range_bin(d), self._power_bin(p), c, name)
        if age <= 1 and s.tick - self.last_virtual.get(e.id, -100) >= 7:
            self.virtual.append(Virtual(s.p, s.tick, p, b, side, e.id, c, aims))
            self.last_virtual[e.id] = s.tick
            self.virtual_features[(e.id, s.tick)] = self.current_features

    def confirmed_fire(self, origin, tick, power, direction, bullet_id=None):
        super().confirmed_fire(origin, tick, power, direction, bullet_id)
        record = self.pending_nemesis_shot
        self.pending_nemesis_shot = None
        if record is not None and bullet_id is not None:
            mode, r, p, c, name = record
            self.model.pending_power[bullet_id] = (mode, r, p, c, name)
            if len(self.model.pending_power) > 256:
                self.model.pending_power.pop(next(iter(self.model.pending_power)))

    def bullet_result(self, bullet_id, hit):
        record = self.model.pending_power.pop(bullet_id, None) if bullet_id is not None else None
        if record:
            mode, r, p, _, name = record
            a = self.model.power_stats[(mode, r, p)]
            a[0] += float(bool(hit))
            a[1] += 1.0
            b = self.model.arm_stats[(mode, r, name)]
            b[0] += float(bool(hit))
            b[1] += 1.0
            self.model.stats["nemesis_shots_resolved"] += 1
        super().bullet_result(bullet_id, hit)

    def movement(self, s, e, a, deadline=None):
        if "beam" not in self.nemesis_flags or not (self.incoming or s.count > 1):
            return super().movement(s, e, a, deadline)
        if deadline is not None and time.perf_counter() >= deadline - 0.00015:
            self.model.stats["nemesis_budget_fallback"] += 1
            return self._safe_fallback(s, e, a)
        waves = sorted(
            (w for w in self.incoming if w.radius(s.tick) < dist(w.origin, s.p) + 28),
            key=lambda w: abs(dist(w.origin, s.p) - w.radius(s.tick)),
        )[:3]
        opponents = [n for n in self.enemies.values() if s.tick - n.tick < 22]
        anchor = angle(s.p, e.p) if e else s.heading
        controls = [(anchor + ang, 8) for ang in (90, -90, 145, -145, 50, -50, 180, 0)]
        shift = (s.tick // 3) % len(controls)
        controls = controls[shift:] + controls[:shift]
        horizon = 9 if waves else 7

        def segment(node, choice, stage):
            p, h, v, cost, chosen = node
            heading, speed = choice
            for i in range(1, horizon + 1):
                wanted = (
                    self.wall_smooth(p, heading, sign(norm(heading - h)), 70)
                    if self.wall(project(p, heading, 70)) < 35
                    else heading
                )
                turn, goal = self.drive(p, h, v, wanted, speed)
                h += turn
                v = next_speed(v, goal)
                raw = project(p, h, v)
                p = self.bound(raw)
                if raw != p:
                    cost += 50
                    v = 0
                if i % 3 == 0:
                    wall = self.wall(p)
                    cost += self.params["wall_weight"] * (70 / max(9, wall - 13)) ** 2
                    if s.count > 1:
                        for n in opponents[:6]:
                            q = self.bound(
                                project(n.p, n.heading, n.speed * min(stage * horizon + i + s.tick - n.tick, 12))
                            )
                            cost += self.params["melee_repulsion"] * (170 / max(40, dist(p, q))) ** 2
                        cost += (
                            self.params["center_weight"]
                            * max(0, 1 - dist(p, (self.w / 2, self.h / 2)) / (min(self.w, self.h) / 2)) ** 2
                        )
                    elif e:
                        d = dist(p, e.p)
                        cost += 0.06 * ((d - self.params["orbit_distance"]) / 100) ** 2
                    for w in waves:
                        diff = abs(w.radius(s.tick + stage * horizon + i) - dist(w.origin, p))
                        if diff < 30:
                            cost += self.params["wave_weight"] * self.wave_cost(w, p) * max(0.1, 1 - diff / 30)
            return p, h, v, cost, chosen or choice

        root = (s.p, s.heading, s.speed, 0.0, None)
        ranked = []
        for choice in controls:
            if ranked and deadline is not None and time.perf_counter() >= deadline - 0.0002:
                break
            ranked.append(segment(root, choice, 0))
        if not ranked:
            self.model.stats["nemesis_budget_fallback"] += 1
            return self._safe_fallback(s, e, a)
        ranked.sort(key=lambda x: x[3])
        best = ranked[0]
        second = []
        for node in ranked[:2]:
            if deadline is not None and time.perf_counter() >= deadline - 0.00025:
                break
            for off in (0, 90, -90):
                if deadline is not None and time.perf_counter() >= deadline - 0.00025:
                    break
                second.append(segment(node, (node[4][0] + off, 8), 1))
        if second:
            best = min(second, key=lambda x: x[3])
        wanted, speed = best[4]
        wanted = self.wall_smooth(s.p, wanted, sign(norm(wanted - s.heading)), 80)
        a.turn, a.speed = self.drive(s.p, s.heading, s.speed, wanted, speed)
        a.mode = "MELEE" if s.count > 1 else ("DUEL" if e else "SEARCH")
        self.model.stats["nemesis_beam_decisions"] += 1

    def _safe_fallback(self, s, e, a):
        direction = angle(s.p, e.p) + (90 * self.orbit) if e else s.heading + 30 * self.orbit
        wanted = self.wall_smooth(s.p, direction, self.orbit, 90)
        a.turn, a.speed = self.drive(s.p, s.heading, s.speed, wanted, 8)
        a.mode = "MELEE" if s.count > 1 else ("DUEL" if e else "SEARCH")


class NemesisHybridBrain(NemesisBrain):
    def __init__(self, *args, profiles=None, **kwargs):
        conf = profiles or dict(
            duel=CHAMPION_PROFILES["duel"],
            melee=CHAMPION_PROFILES["melee"],
            styles={"duel": "NemesisAim", "melee": "NemesisMelee"},
        )
        styles = conf["styles"]
        if set(styles) != {"duel", "melee"} or not all(v in NEMESIS_FLAGS for v in styles.values()):
            raise ValueError("Invalid hybrid styles")
        self.mode_styles = styles.copy()
        super().__init__(
            *args,
            style=self.mode_styles["duel"],
            profiles={m: conf[m] for m in ("duel", "melee")},
            **kwargs,
        )

    def observe_self(self, s):
        super().observe_self(s)
        self.nemesis_flags = NEMESIS_FLAGS[self.mode_styles[self.mode]].copy()
        self.flags = self._predator_flags()
