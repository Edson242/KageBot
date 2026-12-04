from collections import defaultdict
import math
import time

from brain import (
    Action,
    angle,
    bullet_speed,
    clamp,
    damage,
    dist,
    lethal,
    next_speed,
    norm,
    project,
    sign,
)
from nemesis import (
    FEATURE_WEIGHTS,
    NemesisBrain,
    NemesisModel,
    VectorNeighbors,
    np,
)
from predator import FastNeighbors

PERF_STYLES = ("PerfCache", "PerfFire", "PerfBudget", "PerfBalanced")

PERF_FLAGS = {
    "PerfCache": {"cache"},
    "PerfFire": {"cache", "power"},
    "PerfBudget": {"cache", "movement"},
    "PerfBalanced": {"cache", "power", "movement"},
}


class CachedNeighbors(VectorNeighbors):
    def __init__(self, capacity=512, weights=FEATURE_WEIGHTS):
        super().__init__(capacity, weights)
        self._vec_weights = np.asarray(self.weights, dtype=np.float64) if np is not None else None
        self._grid = np.arange(31, dtype=np.float64)[None, :] if np is not None else None

    def density(self, key, features, k=28):
        samples = self.data.get(key, ())
        count = len(samples)
        if count < 8:
            return None
        if np is not None and count >= 48:
            cached = self._cache.get(key)
            if cached is None or cached[0] != count:
                xs = np.array([r[0] for r in samples], dtype=np.float64)
                gf = np.array([r[1] for r in samples], dtype=np.float64)
                strength = np.array([r[2] for r in samples], dtype=np.float64)
                cached = (count, xs, gf, strength)
                self._cache[key] = cached
            _, xs, gf, strength = cached
            q = np.asarray(features, dtype=np.float64)
            dx = xs - q
            d = np.einsum("ij,j,ij->i", dx, self._vec_weights, dx)
            n = min(k, count)
            if count > n:
                idx = np.argpartition(d, n - 1)[:n]
                idx = idx[np.argsort(d[idx], kind="stable")]
            else:
                idx = np.argsort(d, kind="stable")
            contributions = strength[idx] / (0.045 + d[idx])
            centers = (gf[idx] + 1) * 15
            delta = (self._grid - centers[:, None]) / 1.25
            bins = np.sum(contributions[:, None] / (1 + delta * delta), axis=0) / max(
                1e-9, float(contributions.sum())
            )
            return bins.tolist(), count
        return FastNeighbors.density(self, key, features, k)


class PerformanceModel(NemesisModel):
    def __init__(self):
        super().__init__()
        self.knn = CachedNeighbors()
        self.surf_knn = CachedNeighbors(384)
        self.reaction = CachedNeighbors(384)


class PerformanceBrain(NemesisBrain):
    def __init__(self, *args, style="PerfBalanced", **kwargs):
        if style not in PERF_FLAGS:
            raise ValueError("Unknown Performance style: " + str(style))
        self.performance_style = style
        self.perf_flags = PERF_FLAGS[style].copy()
        self._seen_tick = None
        self._cached_gun = None
        self._movement_cache = None
        super().__init__(*args, style="NemesisAim", **kwargs)

    def observe_self(self, s):
        if self._seen_tick == s.tick:
            self.model.stats["perf_duplicate_observe_avoided"] += 1
            return
        self._seen_tick = s.tick
        super().observe_self(s)

    def _power_choice(self, s, e):
        if "power" not in self.perf_flags:
            return super()._power_choice(s, e)
        d = dist(s.p, e.p)
        cap = min(
            3.0,
            self.params["melee_power"] if s.count > 1 else 3.0,
            max(0.1, lethal(e.energy) + 0.04),
            s.energy - 0.15,
        )
        if s.energy < 24:
            cap = min(cap, max(0.35, s.energy / 10))
        if cap < 0.1:
            return None
        nominal = clamp(self.params["power_scale"] / max(100, d), 0.65, 3.0)
        trial = {
            clamp(p * self.params["aggression"], 0.1, cap)
            for p in (0.5, 0.8, 1.1, 1.45, 1.8, 2.2, 2.65, 3.0, nominal)
        }
        angle_to = angle(s.p, e.p)
        lateral = abs(e.speed * math.sin(math.radians(e.heading - angle_to)))
        turn = abs(e.turn)
        best = None
        best_value = -float("inf")
        for p in sorted(trial):
            flight = d / bullet_speed(p)
            prior = clamp(0.9 / (1 + 0.11 * flight * lateral / 8 + 0.045 * flight * turn / 5), 0.055, 0.92)
            key = (self.mode, self._range_bin(d), self._power_bin(p))
            h, n = self.model.power_stats[key]
            chance = self.probability(prior, h, n, weight=24.0)
            reward = chance * min(e.energy, damage(p))
            net_energy = 3 * p * chance - p
            risk = 1.15 if s.energy < 25 else 0.65
            ticks = (1 + p / 5) / self.cooling
            score = (reward + risk * net_energy) / ticks
            score -= 0.00085 * flight + 0.0035 * (p - nominal) ** 2
            if s.count > 1:
                score -= 0.0018 * p
            if score > best_value:
                best_value = score
                best = p
        self.model.stats["perf_power_decisions"] += 1
        return best

    def gun(self, s, e, a):
        if not e or s.energy <= 0.2:
            return
        cache = self._cached_gun
        if (
            "cache" in self.perf_flags
            and cache
            and cache[0] == e.id
            and cache[1] == self.mode
            and 0 < s.tick - cache[2] <= 2
            and s.heat > self.cooling * 5
            and s.tick - e.tick <= 4
        ):
            a.gun = clamp(norm(cache[3] - s.gun), -20, 20)
            a.model = cache[4]
            self.model.stats["perf_gun_cache_hits"] += 1
            self.pending_nemesis_shot = None
            return
        super().gun(s, e, a)
        if a.model != "none":
            if abs(a.gun) < 19.999:
                self._cached_gun = (e.id, self.mode, s.tick, (s.gun + a.gun) % 360, a.model)
            else:
                self._cached_gun = None

    def movement(self, s, e, a, deadline=None):
        if "movement" not in self.perf_flags:
            return super().movement(s, e, a, deadline)
        if deadline is not None and time.perf_counter() > deadline - 0.00035:
            self.model.stats["perf_movement_fallback"] += 1
            return self._safe_fallback(s, e, a)
        cached = self._movement_cache
        if (
            cached
            and s.tick - cached[0] <= 2
            and cached[1] == self.mode
            and not self.incoming
            and self.wall(s.p) > 100
            and (not e or (e.id == cached[2] and dist(e.p, cached[3]) < 30))
        ):
            wanted, speed = cached[4:6]
            a.turn, a.speed = self.drive(s.p, s.heading, s.speed, wanted, speed)
            a.mode = "MELEE" if s.count > 1 else "DUEL"
            self.model.stats["perf_movement_cache_hits"] += 1
            return
        anchor = angle(s.p, e.p) if e else s.heading
        choices = [anchor + off for off in (90, -90, 125, -125, 55, -55)]
        if s.tick % 2:
            choices.reverse()
        waves = sorted(
            (w for w in self.incoming if w.radius(s.tick) < dist(w.origin, s.p) + 40),
            key=lambda w: abs(dist(w.origin, s.p) - w.radius(s.tick)),
        )[:3]
        enemies = [n for n in self.enemies.values() if s.tick - n.tick < 22][:6]
        horizon = 13 if waves else 9
        best = None
        lowest = float("inf")
        for wanted in choices:
            if best is not None and deadline is not None and time.perf_counter() >= deadline - 0.0003:
                break
            p = s.p
            v = s.speed
            h = s.heading
            cost = 0.0
            hit = set()
            for t in range(1, horizon + 1):
                if t % 3 == 0 and deadline is not None and time.perf_counter() >= deadline - 0.0002:
                    break
                safe = (
                    self.wall_smooth(p, wanted, sign(norm(wanted - h)), 65)
                    if self.wall(project(p, wanted, 65)) < 35
                    else wanted
                )
                turn, goal = self.drive(p, h, v, safe, 8)
                h += turn
                v = next_speed(v, goal)
                raw = project(p, h, v)
                p = self.bound(raw)
                if raw != p:
                    cost += 60
                    v = 0
                if t % 3:
                    continue
                wall = self.wall(p)
                cost += self.params["wall_weight"] * (70 / max(8, wall - 12)) ** 2
                if s.count > 1:
                    for n in enemies:
                        q = self.bound(project(n.p, n.heading, n.speed * min(t + s.tick - n.tick, 12)))
                        d = dist(p, q)
                        cost += self.params["melee_repulsion"] * (175 / max(40, d)) ** 2
                        if d < 45:
                            cost += 10
                    cx, cy = self.w / 2, self.h / 2
                    cost += self.params["center_weight"] * max(0, 1 - dist(p, (cx, cy)) / (min(self.w, self.h) / 2)) ** 2
                elif e:
                    cost += 0.06 * ((dist(p, e.p) - self.params["orbit_distance"]) / 100) ** 2
                for i, w in enumerate(waves):
                    if i in hit:
                        continue
                    if w.radius(s.tick + t) >= dist(w.origin, p) - 18:
                        hit.add(i)
                        cost += self.params["wave_weight"] * w.confidence * damage(w.power) * self.wave_cost(w, p)
            if wanted == anchor + 90 * self.orbit:
                cost -= 0.15
            if cost < lowest:
                best = wanted
                lowest = cost
        if best is None:
            self.model.stats["perf_movement_fallback"] += 1
            return self._safe_fallback(s, e, a)
        best = self.wall_smooth(s.p, best, sign(norm(best - s.heading)), 85)
        a.turn, a.speed = self.drive(s.p, s.heading, s.speed, best, 8)
        a.mode = "MELEE" if s.count > 1 else ("DUEL" if e else "SEARCH")
        self._movement_cache = (s.tick, self.mode, e.id if e else None, e.p if e else s.p, best, 8)
        self.model.stats["perf_movement_evaluations"] += 1

    def step(self, s, budget_ms=None):
        start = time.perf_counter()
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
        deadline = None if budget_ms is None else start + max(0.1, budget_ms) / 1000
        if deadline and time.perf_counter() >= deadline - 0.0007:
            self.model.stats["perf_gun_budget_skip"] += 1
        else:
            self.gun(s, e, a)
        if deadline and time.perf_counter() >= deadline - 0.00035:
            self._safe_fallback(s, e, a)
            self.model.stats["perf_budget_fallback"] += 1
        else:
            self.movement(s, e, a, deadline)
        return a


class PerformanceHybridBrain(PerformanceBrain):
    def __init__(self, *args, profiles=None, **kwargs):
        if not profiles or "styles" not in profiles:
            raise ValueError("Hybrid requires duel and melee styles")
        self.mode_styles = dict(profiles["styles"])
        if set(self.mode_styles) != {"duel", "melee"} or any(
            s not in PERF_STYLES for s in self.mode_styles.values()
        ):
            raise ValueError("Invalid performance hybrid styles")
        self._last_hybrid_mode = None
        super().__init__(
            *args,
            style=self.mode_styles["duel"],
            profiles={m: profiles[m] for m in ("duel", "melee")},
            **kwargs,
        )

    def observe_self(self, s):
        super().observe_self(s)
        if self._last_hybrid_mode != self.mode:
            self._last_hybrid_mode = self.mode
            self.perf_flags = PERF_FLAGS[self.mode_styles[self.mode]].copy()
            self._cached_gun = None
            self._movement_cache = None
