from evolution import *
from league_predecessor import ChaosBrain, LeagueBrain
from nemesis import NEMESIS_FLAGS, NemesisBrain, NemesisHybridBrain, NemesisModel
from performance import PERF_STYLES, PerformanceBrain, PerformanceHybridBrain, PerformanceModel
from predator import CHAMPION_PROFILES, FLAGS, HybridBrain, PredatorBrain, PredatorModel, predator_profiles

NAMES = ("GhostBot", "SniperBot", "PredatorBot", "TitanBot", "PhantomBot", "OracleBot", "KageBotMirror")
HOLDOUTS = ("VortexBot", "SentinelBot", "WraithBot")


def new_model(style):
    if style in PERF_STYLES or style == "PerfHybrid":
        return PerformanceModel()
    if style in NEMESIS_FLAGS or style == "NemesisHybrid":
        return NemesisModel()
    if style in FLAGS or style == "Hybrid":
        return PredatorModel()
    if style in ("KageBotMirror", "Legacy", "ChaosBot", "BerserkerBot"):
        return Model()
    return EvolutionModel()


def new_brain(style, w, h, cooling=0.1, model=None, seed=None, profiles=None):
    if style in PERF_STYLES:
        return PerformanceBrain(
            w,
            h,
            cooling,
            model if model is not None else PerformanceModel(),
            seed,
            profiles=profiles or CHAMPION_PROFILES,
            style=style,
        )
    if style == "PerfHybrid":
        return PerformanceHybridBrain(
            w,
            h,
            cooling,
            model if model is not None else PerformanceModel(),
            seed,
            profiles=profiles,
        )
    if style in NEMESIS_FLAGS:
        return NemesisBrain(
            w,
            h,
            cooling,
            model or NemesisModel(),
            seed,
            profiles=profiles or CHAMPION_PROFILES,
            style=style,
        )
    if style == "NemesisHybrid":
        return NemesisHybridBrain(w, h, cooling, model or NemesisModel(), seed, profiles=profiles)
    if style in ("KageBotMirror", "Legacy"):
        return Brain(w, h, cooling, model, seed)
    if style in ("ChaosBot", "BerserkerBot"):
        return ChaosBrain(w, h, cooling, model, seed, style=style)
    if style == "Hybrid":
        return HybridBrain(w, h, cooling, model or PredatorModel(), seed, profiles=profiles)
    if style in FLAGS:
        return PredatorBrain(
            w,
            h,
            cooling,
            model or PredatorModel(),
            seed,
            predator_profiles(style, profiles),
            style=style,
        )
    if style in ("TunedControl", "EvolutionMirror"):
        return EvolutionBrain(w, h, cooling, model, seed, CHAMPION_PROFILES)
    if style in ("Evolution", "Champion"):
        return EvolutionBrain(w, h, cooling, model, seed, profiles)
    return LeagueBrain(w, h, cooling, model, seed, style=style)
