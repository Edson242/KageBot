import json
from pathlib import Path
import time

from robocode_tank_royale.bot_api import Bot, BotInfo

from brain import Scan, State
from league import new_brain, new_model


class CompetitionBot(Bot):
    def __init__(self, entry):
        root = Path(entry).resolve().parent
        self.root = root
        self.cfg = json.loads((root / "bot_config.json").read_text())
        self.style = self.cfg["style"]
        self.model = new_model(self.style)
        self.brain = None
        self.pending = []
        self.last_state = None
        self.round_slow_max = 0.0
        self.round_time_ms = 0.0
        self.last_stats = {}
        self.round_no = 0
        super().__init__(BotInfo.from_file(str(Path(entry).with_suffix(".json"))))

    def snapshot(self):
        return State(
            self.x,
            self.y,
            self.direction,
            self.speed,
            self.turn_number,
            self.energy,
            self.gun_direction,
            self.radar_direction,
            self.gun_heat,
            self.enemy_count,
        )

    def on_game_started(self, e):
        self.model = new_model(self.style)
        self.pending = []
        self.brain = None
        self.last_stats = {}
        self.round_no = 0

    def on_round_started(self, e):
        if hasattr(self.model, "shot_context"):
            self.model.shot_context.clear()
        if hasattr(self.model, "pending_power"):
            self.model.pending_power.clear()
        self.brain = None
        self.pending = []
        self.round_slow_max = 0.0
        self.round_time_ms = 0.0
        self.last_state = None

    def run(self):
        self.brain = new_brain(
            self.style,
            self.arena_width,
            self.arena_height,
            self.gun_cooling_rate,
            self.model,
            profiles=self.cfg.get("profiles"),
        )
        self.adjust_gun_for_body_turn = True
        self.adjust_radar_for_body_turn = True
        self.adjust_radar_for_gun_turn = True
        self.set_fire_assist(False)
        while self.running:
            t0 = time.perf_counter()
            state = self.snapshot()
            self.last_state = state
            self.brain.observe_self(state)
            self.flush(state)
            budget = max(0.2, min(7.0, self.time_left / 1000 - 2.5 - (time.perf_counter() - t0) * 1000))
            a = self.brain.step(state, budget_ms=budget)
            self.model.stats["turns"] += 1
            self.model.stats["mode_" + a.mode] += 1
            self.turn_rate = a.turn
            self.target_speed = a.speed
            self.gun_turn_rate = a.gun
            self.radar_turn_rate = a.radar
            self.set_fire(a.fire)
            dt = (time.perf_counter() - t0) * 1000
            self.round_slow_max = max(self.round_slow_max, dt)
            self.round_time_ms += dt
            self.go()

    def flush(self, s):
        pending, self.pending = self.pending, []
        for typ, data in pending:
            if typ == "death":
                self.brain.death(data)
            elif typ == "correction":
                self.brain.correction(*data)
            elif typ == "hit":
                self.brain.hit(*data)
            elif typ == "collision":
                self.brain.collision(data)
        for typ, data in pending:
            if typ == "scan":
                self.brain.scan(data, self.brain.positions.get(data.tick, s))

    def on_scanned_bot(self, e):
        self.pending.append(
            ("scan", Scan(e.x, e.y, e.direction, e.speed, e.turn_number, e.energy, e.scanned_bot_id))
        )

    def on_bullet_hit(self, e):
        self.pending.append(("correction", (e.victim_id, e.turn_number, -e.damage)))
        self.model.stats["hits"] += 1
        if self.brain and hasattr(self.brain, "bullet_result") and hasattr(e, "bullet"):
            self.brain.bullet_result(getattr(e.bullet, "bullet_id", None), True)
        self.model.stats["damage_milli"] += round(e.damage * 1000)

    def on_bullet_fired(self, e):
        self.model.stats["shots"] += 1
        if self.brain:
            self.model.stats["shot_" + self.brain.last_fire_model] += 1
        if self.brain and hasattr(self.brain, "confirmed_fire") and hasattr(e, "bullet"):
            b = e.bullet
            self.brain.confirmed_fire((b.x, b.y), e.turn_number, b.power, b.direction, getattr(b, "bullet_id", None))

    def on_bullet_hit_wall(self, e):
        if self.brain and hasattr(self.brain, "bullet_result") and hasattr(e, "bullet"):
            self.brain.bullet_result(getattr(e.bullet, "bullet_id", None), False)

    def on_bullet_hit_bullet(self, e):
        if self.brain and hasattr(self.brain, "bullet_result") and hasattr(e, "bullet"):
            self.brain.bullet_result(getattr(e.bullet, "bullet_id", None), False)

    def on_hit_by_bullet(self, e):
        b = e.bullet
        self.pending.append(("hit", (b.owner_id, b.power, (b.x, b.y), b.direction, e.turn_number)))
        if hasattr(e, "damage"):
            self.model.stats["received_damage_milli"] += round(e.damage * 1000)

    def on_bot_death(self, e):
        self.pending.append(("death", e.victim_id))

    def on_hit_wall(self, e):
        self.model.stats["wall_hits"] += 1
        self.pending.append(("collision", e.turn_number))

    def on_hit_bot(self, e):
        self.model.stats["bot_collisions"] += 1
        self.pending.append(("correction", (e.victim_id, e.turn_number, -0.6)))
        self.pending.append(("collision", e.turn_number))

    def on_skipped_turn(self, e):
        self.model.stats["skipped"] += 1

    def on_won_round(self, e):
        self.model.stats["wins"] += 1

    def on_round_ended(self, e):
        self.round_no += 1
        stats = dict(self.model.stats)
        delta = {k: v - self.last_stats.get(k, 0) for k, v in stats.items()}
        self.last_stats = stats
        row = dict(
            round=self.round_no,
            style=self.style,
            **delta,
            max_decision_ms=round(self.round_slow_max, 3),
            mean_decision_ms=round(self.round_time_ms / max(1, delta.get("turns", 0)), 3),
            last_observed_energy=round(self.last_state.energy, 3) if self.last_state else None,
        )
        if self.cfg.get("telemetry"):
            try:
                with (self.root / "telemetry.jsonl").open("a", encoding="utf8") as f:
                    f.write(json.dumps(row) + "\n")
            except OSError as exc:
                print("Telemetry error:", exc, flush=True)
        print("KAGE_STATS " + json.dumps(row), flush=True)
