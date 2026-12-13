"""Set planner: for a fixed running order, decide where each track enters, lands (drops), and leaves,
how each transition transfers tension/emotion, and which cues mark it.

Pure: takes TrackFeatures + PlanInputs + a profile, returns a plan dict. No library or DB
access, so it is fast to test and safe to call from an optimizer loop.

Supports two modes controlled by `prof["edm_mode"]`:
* Classic hook-to-hook mode (`edm_mode: false`, e.g. `kpop`): reproduces the reference 76-track
  golden plan bit-for-bit (`s = L - ov` on blends, `s = L` on cuts).
* EDM tension-transfer mode (`edm_mode: true`, e.g. `festival_edm`, `progressive_edm`, `bass_edm`):
  decouples entry `s` from drop `L` across 6 EDM archetypes (Drop-Swap, Pre-Drop Vocal Switch,
  Anthem Breakdown Entry, Cold Vocal Pickup, Riser Cut, Progressive Blend), enforces solo
  spotlight / DJ breathing-room duration, protects vocal pickups & chorus completeness, and
  enforces content-aware vocal vs instrumental tempo-stretch limits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .. import rbcore
from .features import DROP_ROLES, EMO_AROUSAL, EMO_TENSION, EMO_VALENCE, ROW_BASS, ROW_VOCAL, TrackFeatures
from .techniques import TECHNIQUES, options as tech_options

# learned adjustment: (A, B, A's landing, B's landing, family, E, overlap) -> extra cost
ExtraCost = Callable[[TrackFeatures, TrackFeatures, int, int, str, int, int], float]


@dataclass
class PlanInputs:
    order: list[str]
    landings: dict[str, int] = field(default_factory=dict)     # fixed (verified) landings
    hints: dict[str, int] = field(default_factory=dict)        # approximate landings to refine
    entry_pins: dict[str, int] = field(default_factory=dict)   # optional fixed entry bar `s`
    exit_pins: dict[str, int] = field(default_factory=dict)
    pair_pins: dict[tuple[str, str], dict] = field(default_factory=dict)  # {family?, technique?}
    grid_fix: dict[str, int] = field(default_factory=dict)     # beat offset of the real bar
    names: dict[str, tuple[str, str]] = field(default_factory=dict)       # display (title, artist)


# ----------------------------------------------------------------------------- helpers
def tempo_gap(bpm_a: float, bpm_b: float, half_double: bool = False) -> float:
    """Fractional tempo gap A -> B (optionally allowing half/double time)."""
    if not bpm_a:
        return 1.0
    gap = abs(bpm_b - bpm_a) / bpm_a
    if half_double:
        for r in (2.0, 0.5):
            gap = min(gap, abs(bpm_b * r - bpm_a) / bpm_a)
    return gap


def camelot_ok(x: Optional[str], y: Optional[str]) -> bool:
    if not x or not y:
        return True
    nx, lx, ny, ly = int(x[:-1]), x[-1], int(y[:-1]), y[-1]
    return (lx == ly and min((nx - ny) % 12, (ny - nx) % 12) <= 1) or nx == ny


def first_land(f: TrackFeatures, default_bar: int = 9, edm_mode: bool = False) -> int:
    if edm_mode:
        from .features import find_drops
        drops = find_drops(f, top=8, min_bar=5)
        # Prefer an early-to-mid festival drop with real percussive kick punch & preceding riser
        early = [d for d in drops if d["bar"] <= max(25, int(f.n_bars * 0.62))]
        pool = early or drops
        if pool:
            best = max(pool, key=lambda d: (
                d["score"] + 0.85 * d.get("kick_punch", 0.5) + 0.40 * d.get("riser_score", 0.0)
                - 0.008 * max(0, d["bar"] - 17)
            ))
            return int(best["bar"])
    c = f.chorus_starts()
    return c[0] if c else default_bar


def refine_landing(f: TrackFeatures, pick: int, prof: dict, opener: bool = False) -> int:
    """Move an approximate landing to the strongest real change nearby (or keep it)."""
    lp = prof["landing"]; s = f.strength
    edm = bool(prof.get("edm_mode", False))
    cands = list(range(max(2, pick - lp["search_back"]), min(f.n_bars - 8, pick + lp["search_fwd"])))
    if not cands:
        return max(1, min(pick, f.n_bars))
    sc = {}
    neural_drops = {int(d["bar"]): float(d["score"])
                    for d in (((f.deep or {}).get("ml_struct") or {}).get("drop_priors") or [])}
    for b in cands:
        v = s[b] + lp["bass_weight"] * max(0.0, f.bass_up(b))
        if edm:
            v += 0.55 * f.kick_win(b, min(f.n_bars + 1, b + 4))
            if b in neural_drops:
                v += 0.45 * min(1.5, neural_drops[b])
            if f.is_break(b):
                v -= 1.2   # never land ON the 1-bar pre-drop silence; land on the drop after it!
        sc[b] = v
    best = max(sc, key=sc.get)
    out = pick if sc.get(pick, 0) >= lp["keep_hint_ratio"] * sc[best] or sc[best] < lp["min_strength"] else best
    if opener and 0 <= pick < len(s) and s[pick] > 0.3:
        out = pick
    return out


def overlap_for(f: TrackFeatures, L: int, prof: dict) -> int:
    """Blend length into B: long if B's bars before its landing are one section, else short."""
    long_, short_ = prof["blend"]["overlap_long"], prof["blend"]["overlap_short"]
    s = f.strength
    if L - long_ < 1:
        return max(1, L - 1)
    inside = max(s[L - long_ + 1:L]) if L - long_ + 1 >= 2 else 0
    if inside <= max(0.45, 0.8 * s[L]) and not (prof.get("edm_mode") and f.is_dead_air(L - long_, L)):
        return long_
    return short_ if L - short_ >= 1 else max(1, L - 1)


def _blend_allowed(fa: TrackFeatures, fb: TrackFeatures, E: int, Lb: int, ov: int, prof: dict) -> bool:
    """Check tempo-stretch, vocal-warble, groove-feel, and harmonic-clash gates for a blend."""
    gap = tempo_gap(fa.bpm, fb.bpm, prof["tempo"]["half_double_time"])
    max_inst = prof["tempo"]["blend_max_pct"] / 100.0
    if gap > max_inst:
        return False
    if not prof.get("edm_mode", False):
        vs = prof["blend"]["vocal_stack_pct"]
        return not (fa.win(E - ov, E, ROW_VOCAL) >= vs and fb.win(Lb - ov, Lb, ROW_VOCAL) >= vs)

    # EDM mode: tighter tempo ceiling when sustained vocals are exposed (prevents elastique warble)
    max_voc = prof["tempo"].get("blend_max_vocal_pct", prof["tempo"]["blend_max_pct"]) / 100.0
    av_sust = fa.sustained_vocal_win(E - ov, E)
    bv_sust = fb.sustained_vocal_win(Lb - ov, Lb)
    if (av_sust >= 35 or bv_sust >= 35) and gap > max_voc:
        return False
    vs = prof["blend"]["vocal_stack_pct"]
    if (fa.win(E - ov, E, ROW_VOCAL) >= vs and fb.win(Lb - ov, Lb, ROW_VOCAL) >= vs) or (av_sust >= 42 and bv_sust >= 42):
        return False
    # Never blend incompatible active drum grooves (e.g. 4-on-the-floor kick over half-time trap beat)
    if fa.groove_type != fb.groove_type and {fa.groove_type, fb.groove_type} == {"four_on_floor", "half_time"}:
        if fa.kick_win(E - ov, E) >= 0.25 and fb.kick_win(Lb - ov, Lb) >= 0.25:
            return False
    # Dead air in B's incoming window makes a blend pointless pre-roll
    if fb.is_dead_air(Lb - ov, Lb):
        return False
    return True


def exit_score(fa: TrackFeatures, La: int, E: int, ov: int, fam: str, sA: int, prof: dict, mins: float) -> Optional[float]:
    """Cost of leaving A at bar E (lower is better); None if E is not allowed."""
    s = fa.strength; play = prof["play"]; pb = prof["phrase_bars"]
    dur = (E - sA) * fa.bar_sec
    if dur < play["min_sec"] or dur > play["max_sec"]:
        return None
    if s[E] < mins:
        return None
    edm = bool(prof.get("edm_mode", False))
    if edm:
        # Enforce solo spotlight & DJ prep time (time between A's drop/landing and A's mix-out start)
        min_solo = play.get("min_solo_sec", 0)
        out_start = E - ov if fam == "blend" else E
        solo_sec = (out_start - La) * fa.bar_sec
        if min_solo > 0 and solo_sec < min_solo:
            return None

    sc = -s[E] + abs(dur - play["target_sec"]) / (16.0 if edm else 12.0)
    if s[E] < 0.6 and (E - La) % pb:
        sc += 0.8
    if (E - La) % max(1, pb // 2):
        sc += 0.8
    if fam == "blend":
        inside = list(range(max(1, E - ov + 1), E))
        worst = max((s[x] for x in inside), default=0)
        rise = max((fa.energy(x, x + 2) - fa.energy(x - 2, x) for x in inside), default=0)
        if worst > 0.8 * s[E]:
            sc += 1.0 + worst
        if rise > 0.2:
            sc += 1.5
        sc -= 0.5 * min(1.0, s[max(1, E - ov)])

    if edm:
        # Reward complete chorus/drop closure and penalise slicing a vocal chorus/drop in half
        sc -= 0.45 * min(1.2, float(fa.closure[min(E, len(fa.closure) - 1)]))
        ml_st = (fa.deep or {}).get("ml_struct") or {}
        if ml_st:
            out_priors = {int(p["bar"]): float(p["score"]) for p in (ml_st.get("cue_out_priors") or [])}
            if E in out_priors:
                sc -= 0.35 * min(1.3, out_priors[E])
            vhc = ml_st.get("vocal_hook_closure") or []
            if 0 <= E < len(vhc) and float(vhc[E]) > 0.15:
                sc -= 0.30 * float(vhc[E])
        if fa.is_mid_chorus(E):
            sc += 2.4
    return sc


def _edm_tension_adjustment(fa: TrackFeatures, fb: TrackFeatures, La: int, E: int, sB: int, Lb: int,
                            fam: str, arch: str, ov: int, prof: dict) -> float:
    """Conservation of Musical Tension & Harmonic Storytelling score for EDM transitions."""
    adj = 0.0
    _, cam_a = fa.key_at_bar(max(1, E - 4))
    _, cam_b = fb.key_at_bar(min(fb.n_bars, max(1, sB + 2)))
    rel = rbcore.camelot_relation(cam_a, cam_b)

    if fam == "blend":
        if not rel["blend_safe"]:
            adj += 1.9 if rel["score"] == 0 else 1.1
        # Effortless beginner blend when B's build naturally has no bass
        if fb.win(Lb - ov, Lb, ROW_BASS) < 0.25:
            adj -= 0.55 if prof.get("skill_level") == "beginner" else 0.30
        # Penalise two heavy sub-basses fighting throughout the blend
        if fa.sub_win(E - ov, E) > 0.55 and fb.sub_win(Lb - ov, Lb) > 0.55:
            adj += 0.65
        # Neural MuQ / COCOLA stem compatibility adjustment when cached embeddings exist
        ma = ((fa.deep or {}).get("ml_struct") or {}).get("outro_embed")
        mb = ((fb.deep or {}).get("ml_struct") or {}).get("intro_embed")
        if ma and mb and len(ma) == len(mb):
            va = np.asarray(ma, dtype=float); vb = np.asarray(mb, dtype=float)
            sim = float(np.dot(va, vb) / max(1e-8, np.linalg.norm(va) * np.linalg.norm(vb)))
            adj -= 0.45 * (sim - 0.5)
        return adj

    # Cut / FX transitions: match Track A's pre-exit tension to Track B's entry role!
    a_riser = fa.riser_score(E, 8)
    b_kick = fb.kick_win(Lb, min(fb.n_bars + 1, Lb + 4))
    runup = Lb - sB

    if arch in ("drop_swap", "pre_drop_vocal"):
        # Festival Drop-Swap: A's riser builds tension -> B's punchy drop delivers the payoff!
        if a_riser >= 0.50 and b_kick >= 0.35:
            adj -= 1.15 * min(1.25, a_riser)
        elif a_riser < 0.25 and fa.role(max(1, E - 1)) in DROP_ROLES:
            # Back-to-back full drops with zero riser/break between them feels abrupt unless modulated
            adj += 0.45
        if b_kick < 0.18 and fb.bass_up(Lb) < 0.25:
            adj += 1.4  # Don't drop-swap onto a kickless pad!
        # Reward festival +2 / +7 key-boost modulations on high-impact drop swaps
        if rel["move"] in ("energy_boost_plus2", "semitone_surge_plus7", "relative_major_lift"):
            adj -= 0.35
    elif arch in ("breakdown_anthem", "cold_vocal_pickup", "intro_groove"):
        # Emotional Anthem Reset: A finishes its drop cleanly -> B enters on a lush vocal/melodic breakdown
        if a_riser >= 0.65:
            adj += 2.2  # NEVER build a huge riser on A and then deflate into a quiet breakdown!
        elif fa.closure[min(E, len(fa.closure) - 1)] >= 0.45:
            adj -= 0.70
        # Slight preference for concise 8-16 bar breakdowns over meandering 32-bar ones in drop sets
        if runup > 16:
            adj += 0.04 * (runup - 16)
    elif arch == "riser_build":
        # Cutting into B's 8-bar riser after A's drop resolves
        if a_riser >= 0.65:
            adj += 1.2  # Avoid double risers (A builds 8 bars then B builds another 8 bars!)
        else:
            adj -= 0.45 * min(1.2, fb.riser_score(Lb, max(4, runup)))
    return adj


def best_exit(fa: TrackFeatures, fb: TrackFeatures, La: int, Lb: int, sA: int, prof: dict,
              forced_family: Optional[str] = None, extra: Optional[ExtraCost] = None,
              pinned_entry_b: Optional[int] = None) -> Optional[tuple[float, int, str, int]]:
    """(cost, E, family, overlap) for the best way out of A into B, or None."""
    res = best_transition_choice(fa, fb, La, Lb, sA, prof, forced_family=forced_family, extra=extra,
                                 pinned_entry_b=pinned_entry_b)
    if res is None:
        return None
    return res["cost"], res["E"], res["family"], res["overlap"]


def _infer_cut_archetype(fb: TrackFeatures, sB: int, Lb: int, max_ru: int = 24) -> str:
    for ent in fb.entry_points_for(Lb, max_runup_bars=max_ru):
        if int(ent["s"]) == int(sB):
            return str(ent["archetype"])
    if sB >= Lb:
        return "drop_swap"
    if Lb - sB <= 2:
        return "pre_drop_vocal"
    if fb.riser_score(Lb, Lb - sB) >= 0.45:
        return "riser_build"
    return "breakdown_anthem"


def best_transition_choice(fa: TrackFeatures, fb: TrackFeatures, La: int, Lb: int, sA: int, prof: dict,
                           forced_family: Optional[str] = None, extra: Optional[ExtraCost] = None,
                           pinned_entry_b: Optional[int] = None) -> Optional[dict]:
    """Rich transition solver returning `{cost, E, family, overlap, sB, archetype}`."""
    edm = bool(prof.get("edm_mode", False))
    ov = overlap_for(fb, Lb, prof)
    tempo_ok = tempo_gap(fa.bpm, fb.bpm, prof["tempo"]["half_double_time"]) <= prof["tempo"]["blend_max_pct"] / 100
    fams = [forced_family] if forced_family else (["blend", "cut"] if tempo_ok else ["cut"])

    if edm:
        max_ru = int(prof["play"].get("max_runup_bars", 24))
        cut_entries = ([{"s": int(pinned_entry_b), "archetype": _infer_cut_archetype(fb, int(pinned_entry_b), Lb, max_ru)}]
                       if pinned_entry_b else fb.entry_points_for(Lb, max_runup_bars=max_ru))
    else:
        cut_entries = [{"s": int(pinned_entry_b or Lb), "archetype": "drop_swap"}]

    best: Optional[dict] = None
    for mins in prof["exit"]["strength_ladder"]:
        if best is not None:
            break
        for fam in fams:
            for E in range(La + prof["play"]["min_bars_after_landing"], fa.n_bars - 1):
                if fam == "blend":
                    if not forced_family and not _blend_allowed(fa, fb, E, Lb, ov, prof):
                        continue
                    sB = int(pinned_entry_b) if pinned_entry_b else max(1, Lb - ov)
                    eff_ov = max(1, Lb - sB) if pinned_entry_b else ov
                    sc = exit_score(fa, La, E, eff_ov, "blend", sA, prof, mins)
                    if sc is None:
                        continue
                    if edm:
                        sc += _edm_tension_adjustment(fa, fb, La, E, sB, Lb, "blend", "progressive_blend", eff_ov, prof)
                    if extra is not None:
                        sc += extra(fa, fb, La, Lb, "blend", E, eff_ov)
                    if best is None or sc < best["cost"]:
                        best = {"cost": float(sc), "E": E, "family": "blend", "overlap": eff_ov,
                                "sB": sB, "archetype": "progressive_blend"}
                else:
                    base_sc = exit_score(fa, La, E, ov, "cut", sA, prof, mins)
                    if base_sc is None:
                        continue
                    if tempo_ok:
                        base_sc += prof["blend"]["prefer_blend_bonus"]
                    for ent in cut_entries:
                        sB = ent["s"]
                        arch = ent["archetype"]
                        sc = base_sc
                        if edm:
                            sc += _edm_tension_adjustment(fa, fb, La, E, sB, Lb, "cut", arch, 0, prof)
                        if extra is not None:
                            sc += extra(fa, fb, La, Lb, "cut", E, 0)
                        if best is None or sc < best["cost"]:
                            best = {"cost": float(sc), "E": E, "family": "cut", "overlap": ov,
                                    "sB": sB, "archetype": arch}
    if best is None:
        return None
    if forced_family:
        best["family"] = forced_family
    return best


def closer_exit(f: TrackFeatures, L: int, sA: int, prof: dict) -> int:
    c = prof["closer"]; s = f.strength
    edm = bool(prof.get("edm_mode", False))
    cands = [b for b in range(L + c["min_bars_after_landing"], f.n_bars - 1)
             if s[b] >= 0.3 and (b - sA) * f.bar_sec <= c["max_sec"] and not (edm and f.is_mid_chorus(b))]
    if cands:
        return max(cands, key=lambda b: s[b] + (0.4 * f.closure[b] if edm else 0.0) - abs((b - sA) * f.bar_sec - c["target_sec"]) / 15)
    return min(L + c["fallback_bars"], max(L + 1, f.n_bars))


def fallback_exit(f: TrackFeatures, L: int, prof: dict) -> int:
    """Used when no bar passes the exit rules: leave on the last whole phrase after the landing."""
    pb = prof["phrase_bars"]
    k = max(1, (f.n_bars - 1 - L) // pb)
    return min(L + pb * k, f.n_bars)


def short_name(t: str, n: int = 22) -> str:
    return t if len(t) <= n else t[:n - 1].rstrip() + "."


def place(bar: int, beat_offset: int) -> tuple[int, int]:
    """(bar, beat) on the rekordbox grid for a real bar start that is `beat_offset` beats from the grid's bar."""
    if beat_offset == 0:
        return bar, 1
    idx = (bar - 1) * 4 + beat_offset
    return max(1, idx // 4 + 1), idx % 4 + 1


# ----------------------------------------------------------------------------- planner
def plan(fs: list[TrackFeatures], inp: PlanInputs, prof: dict, extra: Optional[ExtraCost] = None) -> dict:
    N = len(fs)
    if N < 2:
        raise ValueError("a set needs at least two tracks")
    edm = bool(prof.get("edm_mode", False))
    skill = prof.get("skill_level", "intermediate")
    F = {i + 1: f for i, f in enumerate(fs)}
    ID = {i: F[i].id for i in F}
    warnings: list[str] = []

    def title(i: int) -> str:
        nm = inp.names.get(ID[i])
        return (nm[0] if nm and nm[0] else F[i].title) or ID[i]

    def artist(i: int) -> str:
        nm = inp.names.get(ID[i])
        return (nm[1] if nm and nm[1] is not None else F[i].artist) or ""

    # 1) landings
    LAND: dict[int, int] = {}
    for i in F:
        if ID[i] in inp.landings:
            LAND[i] = int(inp.landings[ID[i]])
        else:
            pick = int(inp.hints.get(ID[i]) or first_land(F[i], prof["landing"]["default_bar"], edm_mode=edm))
            LAND[i] = refine_landing(F[i], pick, prof, opener=(i == 1))
        if not 1 <= LAND[i] <= F[i].n_bars:
            raise ValueError(f"{title(i)}: landing bar {LAND[i]} is outside the track (1-{F[i].n_bars})")

    # 2) exits, entries (`sB`), archetypes, and families, in order
    PLAN: dict[int, dict] = {}
    FAM: dict[int, str] = {}
    OV: dict[int, int] = {}
    ARCH: dict[int, str] = {}
    COST: dict[int, float] = {}
    NEXT_S: dict[int, int] = {1: int(inp.entry_pins.get(ID[1], 1))}

    for a in range(1, N + 1):
        L = LAND[a]
        sA = max(1, NEXT_S[a])
        if a == N:
            PLAN[a] = dict(s=sA, L=L, E=inp.exit_pins.get(ID[a]) or closer_exit(F[a], L, sA, prof))
            break
        b = a + 1
        pin = inp.pair_pins.get((ID[a], ID[b])) or {}
        ep_b = inp.entry_pins.get(ID[b])
        res = best_transition_choice(F[a], F[b], L, LAND[b], sA, prof,
                                     forced_family=pin.get("family"), extra=extra, pinned_entry_b=ep_b)
        if res is None:
            # Relax play-length & solo windows progressively if track is an unusually short/long edit
            loose = {**prof, "play": {**prof["play"], "min_sec": 0, "max_sec": 10 ** 6, "min_solo_sec": 0}}
            res = best_transition_choice(F[a], F[b], L, LAND[b], sA, loose,
                                         forced_family=pin.get("family"), extra=extra, pinned_entry_b=ep_b)
            if res is None:
                ov_fb = overlap_for(F[b], LAND[b], prof)
                fam_fb = pin.get("family") or "cut"
                res = {
                    "cost": 99.0, "E": fallback_exit(F[a], L, prof), "family": fam_fb, "overlap": ov_fb,
                    "sB": max(1, LAND[b] - ov_fb) if fam_fb == "blend" else int(ep_b or LAND[b]),
                    "archetype": "progressive_blend" if fam_fb == "blend" else "drop_swap",
                }
            warnings.append(f"{title(a)}: no exit fits {prof['play']['min_sec']}-{prof['play']['max_sec']}s of play; "
                            f"leaving on bar {res['E']} ({round((res['E'] - sA) * F[a].bar_sec)}s)")
        E = inp.exit_pins.get(ID[a], res["E"])
        fam = res["family"]
        ov = res["overlap"]
        PLAN[a] = dict(s=sA, L=L, E=E)
        FAM[a] = fam
        COST[a] = res["cost"]
        ARCH[a] = res["archetype"]
        OV[b] = ov if fam == "blend" else 0
        NEXT_S[b] = max(1, LAND[b] - ov) if fam == "blend" else int(res["sB"])

    # 3) techniques: pinned ones first, then by fit & skill_level, never the same twice in a row
    allowed = set(prof["techniques"]["allowed"])
    rise = {a: F[a + 1].bpm - F[a].bpm for a in range(1, N)}
    stop_at = None
    cands = [a for a in range(1, N) if FAM[a] == "cut" and rise[a] >= prof["techniques"]["dead_stop_min_rise_bpm"]]
    pinned_stop = any((p or {}).get("technique") == "stop" for p in inp.pair_pins.values())
    if cands and "stop" in allowed and not pinned_stop:
        stop_at = max(cands, key=lambda a: rise[a])

    def opts(a: int) -> list[str]:
        b = a + 1; o = OV.get(b, 0); E = PLAN[a]["E"]; Lb = PLAN[b]["L"]
        av = F[a].win(E - max(o, 4), E, ROW_VOCAL); bv = F[b].win(Lb - max(o, 4), Lb, ROW_VOCAL)
        bbass = F[b].win(Lb - o, Lb, ROW_BASS)
        if edm:
            return [t for t in tech_options(FAM[a], av, bv, bbass, rise[a], archetype=ARCH.get(a, ""),
                                            a_riser=F[a].riser_score(E, 8), skill_level=skill)
                    if t in allowed] or ["cut"]
        return [t for t in tech_options(FAM[a], av, bv, bbass, rise[a]) if t in allowed] or ["cut"]

    TECH: dict[int, str] = {}; used: dict[str, int] = {}
    for a in range(1, N):
        pp = inp.pair_pins.get((ID[a], ID[a + 1])) or {}
        pin = pp.get("technique")
        if pin and (pp.get("strict", True) or (pin in opts(a) + ["stop"] and pin != TECH.get(a - 1))):
            TECH[a] = pin; used[pin] = used.get(pin, 0) + 1; continue
        if a == stop_at:
            TECH[a] = "stop"; continue
        o = [t for t in opts(a) if t != TECH.get(a - 1)] or opts(a)
        if "brake" in o and used.get("brake", 0) >= prof["techniques"]["max_brakes"] and len(o) > 1:
            o.remove("brake")
        first = o[0]
        pick = min(o[:3], key=lambda t: (used.get(t, 0) - (1.5 if t == first else 0)))
        TECH[a] = pick; used[pick] = used.get(pick, 0) + 1

    # 4) cues and per-transition explanations
    CUES: dict[int, list[tuple[int, str, str, str, int]]] = {i: [] for i in F}
    rows = []
    for a in range(1, N):
        b = a + 1; p, q = PLAN[a], PLAN[b]; tech = TECH[a]; fam = FAM[a]; E = p["E"]; o = OV.get(b, 0) or 8
        sa, sb = short_name(title(a))[:16], short_name(title(b))[:16]
        pickup_ms = F[b].pickup_offset_ms(q["s"]) if edm else 0
        if fam == "blend":
            CUES[a] += [(E - o, "red", f"OUT START: {sb} in, {o}-bar {tech}", "out_start", 0),
                        (E, "red", f"OUT DONE: {sb} drops, A out", "out_done", 0)]
            CUES[b] += [(q["s"], "green", f"IN START: under {sa} ({o} bars)", "in_start", pickup_ms),
                        (q["L"], "green", f"IN DONE: drop, {sa} gone", "in_done", 0)]
        else:
            word = TECHNIQUES[tech].out_word or "CUT"
            cut_out_s = max(1, min(E - 1, max(p["L"] + 1 if E > p["L"] + 1 else p["s"] + 1, E - 8)))
            left_b = E - cut_out_s
            CUES[a] += [(cut_out_s, "red", f"OUT START: {sb} ready ({left_b} bar{'s' if left_b != 1 else ''})", "out_start", 0),
                        (E, "red", f"OUT DONE: {word} -> {sb}", "out_done", 0)]
            if edm and q["s"] < q["L"]:
                runup = q["L"] - q["s"]
                CUES[b] += [(q["s"], "green", f"IN START: {runup}-bar {ARCH[a].replace('_', ' ')} on {sa} {word.lower()}", "in_start", pickup_ms),
                            (q["L"], "green", f"IN DONE: DROP", "in_done", 0)]
            else:
                CUES[b] += [(q["L"], "green", f"IN: drops on {sa} {word.lower()}", "in", pickup_ms)]

        bo = OV.get(b, 0)
        av = F[a].win(E - max(bo, 4), E, ROW_VOCAL)
        bv = F[b].win(max(1, (q["L"] - bo) if fam == "blend" else q["s"]), max(2, q["L"] if q["s"] < q["L"] else q["L"] + 4), ROW_VOCAL)
        d = F[b].bpm - F[a].bpm; gap = tempo_gap(F[a].bpm, F[b].bpm, prof["tempo"]["half_double_time"])
        _, cam_a = F[a].key_at_bar(max(1, E - 4)) if edm else (F[a].key, F[a].camelot)
        _, cam_b = F[b].key_at_bar(min(F[b].n_bars, q["s"] + 1)) if edm else (F[b].key, F[b].camelot)
        clash = not camelot_ok(cam_a, cam_b)
        rel = rbcore.camelot_relation(cam_a, cam_b)
        why = []
        if fam == "blend":
            why.append(f"{short_name(title(a))} is {'singing' if av >= 50 else 'instrumental'} in its last {o} bars; "
                       f"{short_name(title(b))}'s build ({q['s']}-{q['L'] - 1}) is {'sung' if bv >= 50 else 'instrumental'}"
                       + (" (bassless, zero EQ fight)." if edm and F[b].win(q["s"], q["L"], ROW_BASS) < 0.25 else "."))
            tempo_note = "Same tempo." if abs(d) < 1 else \
                f"B plays at {F[a].bpm:g} during the {o} bars, then ease it to {F[b].bpm:g} ({'+' if d > 0 else ''}{d:.0f} BPM)."
        else:
            arch = ARCH.get(a, "drop_swap")
            if edm and arch == "drop_swap" and F[a].riser_score(E, 8) >= 0.45:
                why.append(f"Drop swap: {short_name(title(a))}'s riser builds tension to bar {E}, and {short_name(title(b))}'s drop slams in on bar {q['L']}.")
            elif edm and arch == "pre_drop_vocal":
                why.append(f"Pre-drop hook switch: {short_name(title(b))} enters {q['L'] - q['s']} bar(s) before its drop (bar {q['s']}) so its vocal callout hits clean before bar {q['L']}.")
            elif edm and q["s"] < q["L"]:
                why.append(f"Anthem entry: {short_name(title(a))} finishes its drop phrase at bar {E}, handing off into {short_name(title(b))}'s {q['L'] - q['s']}-bar {arch.replace('_', ' ')} (bar {q['s']} → drop at {q['L']}).")
            else:
                if gap > prof["tempo"]["blend_max_pct"] / 100:
                    why.append(f"Tempo jumps {abs(d):.0f} BPM, too far to blend.")
                elif edm and gap > prof["tempo"].get("blend_max_vocal_pct", 6.5) / 100:
                    why.append(f"Tempo gap ({gap * 100:.1f}%) would warble the vocals in a blend; clean {TECHNIQUES[tech].name.lower()} instead.")
                else:
                    why.append("Both are singing at this point, so a blend would put two vocals on top of each other.")
                why.append(f"{short_name(title(b))} starts right on its hook at bar {q['L']}.")
            if edm and pickup_ms < -30:
                why.append(f"Cue sits {abs(pickup_ms)} ms before bar {q['s']} so the vocal pickup isn't clipped.")
            tempo_note = f"B at its own {F[b].bpm:g} BPM ({'+' if d > 0 else ''}{d:.0f})."
        if clash:
            if edm and fam == "cut" and rel["move"] in ("energy_boost_plus2", "semitone_surge_plus7"):
                why.append(f"Harmonic energy boost ({cam_a} → {cam_b}, {rel['reason']}) powers up the cut.")
            else:
                why.append(f"Keys clash ({cam_a} into {cam_b}); keep the overlap thin.")

        a_ar, a_va, a_te = F[a].emotion_win(p["L"], E)
        b_ar, b_va, _ = F[b].emotion_win(q["L"], min(F[b].n_bars + 1, q["L"] + 16))
        solo_a = round(((E - bo if fam == "blend" else E) - p["L"]) * F[a].bar_sec)
        rows.append(dict(
            a=a, b=b, a_id=ID[a], b_id=ID[b], family=fam, technique=tech,
            archetype=ARCH.get(a, "progressive_blend" if fam == "blend" else "drop_swap"),
            overlap=bo, out_start=E - o if fam == "blend" else max(1, min(E - 1, max(p["L"] + 1 if E > p["L"] + 1 else p["s"] + 1, E - 8))), out_done=E,
            b_in=q["s"], b_land=q["L"], b_pickup_ms=pickup_ms,
            a_vocal=round(av), b_vocal=round(bv), gap_pct=round(gap * 100, 1), bpm_delta=round(d, 2),
            key=f"{'clash' if clash else 'ok'} ({cam_a}→{cam_b})", clash=clash,
            key_move=rel["move"], solo_sec=solo_a,
            a_emotion={"arousal": round(a_ar, 2), "valence": round(a_va, 2), "tension": round(a_te, 2)},
            b_emotion={"arousal": round(b_ar, 2), "valence": round(b_va, 2)},
            cost=round(float(COST.get(a, 0.0)), 3), note=" ".join(why), tempo=tempo_note,
        ))

    pN = PLAN[N]
    CUES[N] += [(max(1, pN["E"] - 8), "red", "OUT START: last 8 bars of the set", "out_start", 0),
                (pN["E"], "red", "OUT DONE: echo out, end of set", "out_done", 0)]
    CUES[1] = [(PLAN[1]["s"], "green", "IN START: set opener, start here", "in_start",
                F[1].pickup_offset_ms(PLAN[1]["s"]) if edm else 0),
               (PLAN[1]["L"], "green", "IN DONE: hook", "in_done", 0)] + CUES[1]

    cues = []
    for i in F:
        bars = [c[0] for c in CUES[i]]
        if len(bars) != len(set(bars)):
            warnings.append(f"{title(i)}: two cues on the same bar {sorted(bars)}; plan is cramped")
        for bar, color, comment, role, off_ms in sorted(CUES[i]):
            beat_off = F[i].local_beat_offset(bar, inp.grid_fix.get(ID[i], 0)) if edm else inp.grid_fix.get(ID[i], 0)
            gb, gbeat = place(bar, beat_off)
            cue_row = dict(track_id=ID[i], bar=gb, beat=gbeat, color=color, comment=comment, role=role)
            if off_ms:
                cue_row["offset_ms"] = int(off_ms)
            cues.append(cue_row)

    tracks = []
    for i in F:
        p = PLAN[i]
        ar, va, te = F[i].emotion_win(p["L"], max(p["L"] + 1, p["E"]))
        tracks.append(dict(
            pos=i, track_id=ID[i], s=p["s"], land=p["L"], e=p["E"],
            family=FAM.get(i), technique=TECH.get(i), overlap=OV.get(i + 1, 0) if i < N else None,
            play_sec=round((p["E"] - p["s"]) * F[i].bar_sec),
            info=dict(title=title(i), artist=artist(i), bpm=F[i].bpm, camelot=F[i].camelot,
                      groove=F[i].groove_type, drop_role=F[i].role(p["L"]),
                      arousal=round(ar, 2), valence=round(va, 2), tension=round(te, 2)),
        ))
    for r in rows:
        tracks[r["a"] - 1]["info"]["out"] = r
    play = [t["play_sec"] for t in tracks]
    total = sum(play) - sum(r["overlap"] * F[r["a"]].bar_sec for r in rows if r["family"] == "blend")
    srt = sorted(play)
    summary = dict(
        tracks=N, blends=sum(r["family"] == "blend" for r in rows), cuts=sum(r["family"] == "cut" for r in rows),
        cues=len(cues), minutes=round(total / 60, 1), play_sec_min=srt[0], play_sec_median=srt[len(srt) // 2],
        play_sec_max=srt[-1], cost=round(float(sum(COST.values())), 3),
        techniques={t: sum(r["technique"] == t for r in rows) for t in sorted(set(TECH.values()))},
    )
    return dict(tracks=tracks, transitions=rows, cues=cues, summary=summary, warnings=warnings,
                profile=prof["name"])


def plan_cost(fs: list[TrackFeatures], p: dict, prof: dict) -> float:
    """Re-score an existing plan's choices with the planner's own cost (for comparing plans)."""
    F = {f.id: f for f in fs}
    edm = bool(prof.get("edm_mode", False))
    tr = p["tracks"]; total = 0.0
    for t, u in zip(tr, tr[1:]):
        fa, fb = F[t["track_id"]], F[u["track_id"]]
        ov = t.get("overlap") or overlap_for(fb, u["land"], prof)
        sc = exit_score(fa, t["land"], t["e"], ov, t["family"], t["s"], prof, mins=-1e9)
        if sc is None:
            sc = 5.0     # outside the play-length window
        if t["family"] == "cut" and tempo_gap(fa.bpm, fb.bpm, prof["tempo"]["half_double_time"]) <= prof["tempo"]["blend_max_pct"] / 100:
            sc += prof["blend"]["prefer_blend_bonus"]
        if edm:
            max_ru = int(prof["play"].get("max_runup_bars", 24))
            arch = ((t.get("info") or {}).get("out") or {}).get("archetype") or (
                "progressive_blend" if t["family"] == "blend" else _infer_cut_archetype(fb, u["s"], u["land"], max_ru)
            )
            sc += _edm_tension_adjustment(fa, fb, t["land"], t["e"], u["s"], u["land"], t["family"], arch, ov, prof)
        total += sc
    return round(float(total), 3)


__all__ = ["PlanInputs", "plan", "plan_cost", "best_exit", "best_transition_choice", "overlap_for",
           "exit_score", "refine_landing", "first_land", "tempo_gap", "camelot_ok", "place", "np"]
