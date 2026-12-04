from evolution import *


class LeagueBrain(EvolutionBrain):
    def __init__(self, *args, style="GhostBot", **kwargs):
        profiles = profile_config()
        edits = {
            "GhostBot": dict(orbit_distance=340, wave_weight=1.8, aggression=0.9),
            "SniperBot": dict(orbit_distance=380, aggression=0.76, power_scale=460),
            "PredatorBot": dict(orbit_distance=180, aggression=1.35, wave_weight=0.6),
            "TitanBot": dict(orbit_distance=220, aggression=1.35, melee_power=3),
            "PhantomBot": dict(orbit_distance=320, wave_weight=2.25, reversal=0.12),
            "OracleBot": dict(orbit_distance=250, gun_explore=0.23, knn_weight=1.6),
            "VortexBot": dict(orbit_distance=210, aggression=1.12, wave_weight=1.6),
            "SentinelBot": dict(orbit_distance=385, aggression=0.83, wall_weight=0.3),
            "WraithBot": dict(orbit_distance=285, wave_weight=1.85, reversal=0.09, gun_explore=0.18),
        }[style]
        for p in profiles.values():
            p.update(edits)
        super().__init__(*args, profiles=profiles, **kwargs)
        self.style = style
        self.phase_until = 0
        self.phase_speed = 8
        self.phase_side = self.orbit

    def gun(self, s, e, a):
        if self.style in ("PhantomBot", "OracleBot", "SniperBot", "WraithBot"):
            super().gun(s, e, a)
            return
        if not e or s.energy <= 0.2:
            return
        d = dist(s.p, e.p)
        cap = min(3.0, s.energy - 0.15, max(0.1, lethal(e.energy) + 0.05))
        base = 3.0 if self.style in ("TitanBot", "PredatorBot") and d < 350 else clamp(570 / max(100, d), 0.8, 2.8)
        if self.style == "SentinelBot":
            base = min(base, 1.6)
        power = min(cap, base)
        if power < 0.1:
            return
        aims, _, _, _ = Brain.aims(self, s, e, power, s.p)
        name = "circular" if self.style in ("VortexBot", "TitanBot") and abs(e.turn) > 0.5 else "linear"
        if abs(e.speed) < 0.2:
            name = "direct"
        aim = aims[name]
        a.gun = clamp(norm(aim - s.gun), -20, 20)
        a.model = name
        tolerance = max(1, math.degrees(math.atan2(12, max(20, d))))
        if s.tick - e.tick <= 4 and s.heat <= 1e-6 and abs(norm(aim - s.gun)) <= tolerance:
            a.fire = power
            self.last_fire_model = name

    def movement(self, s, e, a, deadline=None):
        if self.style in ("PhantomBot", "WraithBot"):
            super().movement(s, e, a, deadline)
            return
        a.mode = "MELEE" if s.count > 1 else ("DUEL" if e else "SEARCH")
        if s.tick >= self.phase_until:
            self.phase_side = self.rng.choice((-1, 1))
            self.phase_speed = self.rng.choice((3, 5, 8, 8, 8))
            self.phase_until = s.tick + self.rng.randint(8, 28)
        side = self.phase_side
        speed = 8.0
        d = dist(s.p, e.p) if e else 400
        if not e:
            desired = angle(s.p, (self.w / 2, self.h / 2)) if self.wall(s.p) < 90 else s.heading + 25 * side
        else:
            b = angle(s.p, e.p)
            if self.style == "GhostBot":
                desired = b + side * (90 + clamp((320 - d) / 6, -25, 35))
                speed = self.phase_speed
                if self.incoming and s.tick % 17 == 0:
                    self.phase_until = s.tick + 1
            elif self.style == "SniperBot":
                desired = b + side * (90 + clamp((390 - d) / 5, -40, 55))
                speed = 7
            elif self.style == "PredatorBot":
                desired = b + side * (45 if d > 160 else 110)
            elif self.style == "TitanBot":
                desired = b + side * (65 if d > 230 else 100)
                speed = 6 if d < 135 else 8
            elif self.style == "OracleBot":
                desired = b + side * (90 + clamp((250 - d) / 5, -35, 35))
                speed = 8
            elif self.style == "VortexBot":
                desired = b + side * (45 + 45 * math.sin(s.tick / 16))
                speed = 8
            else:
                desired = b + side * (110 if d < 310 else 70)
                speed = 8 if s.heat > 0.2 else self.phase_speed
        if s.count > 1:
            dx, dy = project((0, 0), desired, 1)
            for en in self.enemies.values():
                dd = dist(s.p, en.p)
                if s.tick - en.tick > 22 or dd > 230:
                    continue
                fx, fy = project((0, 0), angle(en.p, s.p), 0.65 * (180 / max(45, dd)) ** 2)
                dx += fx
                dy += fy
            desired = math.degrees(math.atan2(dy, dx))
        desired = self.wall_smooth(s.p, desired, side)
        a.turn, a.speed = self.drive(s.p, s.heading, s.speed, desired, speed)

    def collision(self, t):
        super().collision(t)
        self.phase_until = t
        self.phase_side *= -1


class ChaosBrain(Brain):
    def __init__(self, *args, style="ChaosBot", **kwargs):
        super().__init__(*args, **kwargs)
        self.style = style
        self.until = 0
        self.side = 1
        self.spd = 8

    def movement(self, s, e, a, deadline=None):
        if s.tick >= self.until:
            self.until = s.tick + self.rng.randint(5, 24)
            self.side = self.rng.choice((-1, 1))
            self.spd = self.rng.choice((2, 5, 8, 8))
        b = angle(s.p, e.p) if e else s.heading
        d = dist(s.p, e.p) if e else 300
        wanted = b + self.side * (90 if self.style == "ChaosBot" else 30 if d > 130 else 100)
        wanted = self.wall_smooth(s.p, wanted, self.side)
        speed = self.spd if self.style == "ChaosBot" else 8
        a.turn, a.speed = self.drive(s.p, s.heading, s.speed, wanted, speed)
        a.mode = "MELEE" if s.count > 1 else "DUEL"
