from dataclasses import dataclass, field
import math
from pathlib import Path
import random
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent / "engine"))
from league import *


@dataclass
class Tank:
    p: tuple
    h: float
    gun: float
    radar: float
    v: float = 0.0
    energy: float = 100.0
    heat: float = 3.0
    shots: int = 0
    hits: int = 0
    walls: int = 0
    received: float = 0.0
    damage: float = 0.0
    survival: float = 0.0
    kill: float = 0.0
    ram: float = 0.0
    ledger: dict = field(default_factory=dict)
    last_combat: int = 0
    scanned: set = field(default_factory=set)
    last_radar: float = 0.0


def intersect(a, b, p, r=18):
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    t = clamp(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / max(1e-9, dx * dx + dy * dy), 0, 1)
    return dist((a[0] + t * dx, a[1] + t * dy), p) <= r


def make_positions(n, w, h, rng):
    points = []
    for _ in range(n):
        for _ in range(300):
            p = (rng.uniform(54, w - 54), rng.uniform(54, h - 54))
            if all(dist(p, q) > 85 for q in points):
                break
        else:
            raise ValueError("Arena too small for population")
        points.append(p)
    return points


def battle(styles, seed, profiles=None, champion=None, models=None, w=800, h=600, max_ticks=1600, budget_ms=None):
    rng = random.Random(seed)
    n = len(styles)
    positions = make_positions(n, w, h, rng)
    tanks = [Tank(p, rng.randrange(360), rng.randrange(360), rng.randrange(360)) for p in positions]
    models = models if models is not None else [new_model(k) for k in styles]
    previous_stats = dict(models[0].stats)
    for m in models:
        if hasattr(m, "shot_context"):
            m.shot_context.clear()
    brains = [
        new_brain(
            k,
            w,
            h,
            model=models[i],
            seed=rng.randrange(2**32),
            profiles=(profiles if i == 0 else champion if k == "Champion" else None),
        )
        for i, k in enumerate(styles)
    ]
    bullets = []
    bullet_id = 0
    times = []
    tick = 0
    for tick in range(1, max_ticks + 1):
        alive = [i for i, t in enumerate(tanks) if t.energy > 0]
        if len(alive) <= 1:
            break
        count = len(alive) - 1
        actions = {}
        for i in alive:
            t = tanks[i]
            b = brains[i]
            s = State(*t.p, t.h, t.v, tick, t.energy, t.gun, t.radar, t.heat, count)
            b.observe_self(s)
            for j in sorted(t.scanned):
                if j in alive:
                    q = tanks[j]
                    b.scan(Scan(*q.p, q.h, q.v, tick, q.energy, j), s)
            start = time.perf_counter()
            actions[i] = b.step(s, budget_ms=budget_ms)
            if i == 0:
                times.append((time.perf_counter() - start) * 1000)

        for i in alive:
            t = tanks[i]
            a = actions[i]
            p = a.fire
            if 0.1 <= p <= 3 and t.energy > p and t.heat <= 1e-8:
                t.energy -= p
                t.heat = 1 + p / 5
                t.shots += 1
                t.last_combat = tick
                bullet_id += 1
                bullets.append((i, t.p, t.gun, p, bullet_id))
                if hasattr(brains[i], "confirmed_fire"):
                    brains[i].confirmed_fire(t.p, tick, p, t.gun, bullet_id)
                models[i].stats["shot_" + a.model] += 1

        for i in alive:
            t = tanks[i]
            a = actions[i]
            t.last_radar = t.radar
            t.gun += clamp(a.gun, -20, 20)
            t.radar += clamp(a.radar, -45, 45)
            rate = 10 - 0.75 * abs(t.v)
            t.h += clamp(a.turn, -rate, rate)
            t.v = next_speed(t.v, clamp(a.speed, -8, 8))
            raw = project(t.p, t.h, t.v)
            t.p = (clamp(raw[0], 18, w - 18), clamp(raw[1], 18, h - 18))
            if raw != t.p:
                t.energy -= max(0, abs(t.v) * 0.5 - 1)
                t.v = 0.0
                t.walls += 1
                brains[i].collision(tick + 1)

        for index, i in enumerate(alive):
            for j in alive[index + 1 :]:
                a, b = tanks[i], tanks[j]
                d = dist(a.p, b.p)
                if d < 36:
                    a.energy -= 0.6
                    b.energy -= 0.6
                    a.ram += 1.2
                    b.ram += 1.2
                    a.v = 0.0
                    b.v = 0.0
                    bearing = angle(a.p, b.p) if d > 0.001 else 0
                    shift = (36 - d) / 2 + 0.1
                    a.p = brains[i].bound(project(a.p, bearing + 180, shift))
                    b.p = brains[j].bound(project(b.p, bearing, shift))
                    brains[i].correction(j, tick + 1, -0.6)
                    brains[j].correction(i, tick + 1, -0.6)
                    brains[i].collision(tick + 1)
                    brains[j].collision(tick + 1)

        removed = set()
        for bi, (owner, p, ang, power, bid) in enumerate(bullets):
            if bid in removed:
                continue
            q = project(p, ang, bullet_speed(power))
            for owner2, p2, ang2, power2, bid2 in bullets[bi + 1 :]:
                if owner == owner2 or bid2 in removed:
                    continue
                q2 = project(p2, ang2, bullet_speed(power2))
                if intersect((p[0] - p2[0], p[1] - p2[1]), (q[0] - q2[0], q[1] - q2[1]), (0, 0), 3):
                    removed.update((bid, bid2))
                    for oid, bid_ in ((owner, bid), (owner2, bid2)):
                        if hasattr(brains[oid], "bullet_result"):
                            brains[oid].bullet_result(bid_, False)
                    break

        remain = []
        for i, p, ang, power, bid in bullets:
            if bid in removed:
                continue
            q = project(p, ang, bullet_speed(power))
            victims = [j for j in alive if j != i and tanks[j].energy > 0 and intersect(p, q, tanks[j].p)]
            if victims:
                j = min(victims, key=lambda j: dist(p, tanks[j].p))
                if hasattr(brains[i], "bullet_result"):
                    brains[i].bullet_result(bid, True)
                src, t = tanks[i], tanks[j]
                hurt = min(t.energy, damage(power))
                t.energy -= damage(power)
                t.received += hurt
                t.last_combat = tick
                src.hits += 1
                src.damage += hurt
                src.ledger[j] = src.ledger.get(j, 0) + hurt
                if src.energy > 0:
                    src.energy += 3 * power
                brains[i].correction(j, tick + 1, -damage(power))
                brains[j].hit(i, power, t.p, ang, tick + 1)
                if t.energy <= 0:
                    src.kill += 0.2 * src.ledger[j]
            elif 0 <= q[0] <= w and 0 <= q[1] <= h:
                remain.append((i, q, ang, power, bid))
            elif hasattr(brains[i], "bullet_result"):
                brains[i].bullet_result(bid, False)
        bullets = remain

        for i in alive:
            t = tanks[i]
            t.heat = max(0, t.heat - 0.1)
            if tick - t.last_combat > 450:
                t.energy -= 0.1

        newly = {i for i in alive if tanks[i].energy <= 0}
        survivors = [i for i in alive if i not in newly]
        for i in newly:
            for j in survivors:
                tanks[j].survival += 50
            for b in brains:
                b.death(i)

        for i in survivors:
            t = tanks[i]
            a = actions[i]
            t.scanned = set()
            for j in survivors:
                if i == j:
                    continue
                q = tanks[j]
                bearing = angle(t.p, q.p)
                arc = math.degrees(math.atan2(18, max(18, dist(t.p, q.p))))
                sweep = (bearing - t.last_radar) * sign(a.radar) % 360
                if sweep <= abs(a.radar) + arc or sweep >= 360 - arc:
                    t.scanned.add(j)

        if len(survivors) <= 1:
            break

    survivors = [i for i, t in enumerate(tanks) if t.energy > 0]
    if len(survivors) == 1:
        tanks[survivors[0]].survival += 10 * (n - 1)
    scores = [t.survival + t.damage + t.kill + t.ram for t in tanks]
    own = tanks[0]
    stat_keys = (
        "knn_samples",
        "surf_samples",
        "reaction_samples",
        "shadow_predictions",
        "beam_decisions",
        "shot_react",
        "shot_knn",
        "shot_circular",
    )
    return dict(
        seed=seed,
        win=int(survivors == [0]),
        survived=int(0 in survivors),
        resolved=int(len(survivors) <= 1),
        ticks=tick,
        score=round(scores[0], 5),
        share=round(scores[0] / max(1e-9, sum(scores)), 7),
        damage=round(own.damage, 3),
        received=round(own.received, 3),
        energy=round(max(0, own.energy), 3),
        shots=own.shots,
        hits=own.hits,
        walls=own.walls,
        mean_ms=round(statistics.mean(times), 4) if times else 0.0,
        max_ms=round(max(times), 4) if times else 0.0,
        opponent_scores=[round(v, 3) for v in scores[1:]],
        **{k: models[0].stats.get(k, 0) - previous_stats.get(k, 0) for k in stat_keys},
    )


def series(styles, seeds, profiles=None, champion=None, w=800, h=600, max_ticks=1600, budget_ms=None):
    models = [new_model(k) for k in styles]
    return [battle(styles, s, profiles, champion, models, w, h, max_ticks, budget_ms) for s in seeds]
