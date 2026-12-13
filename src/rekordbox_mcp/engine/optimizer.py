"""Phase 3: optimise a set for musical & emotional flow. Two layers:

1. `optimize_points` - for a FIXED order, dynamic programming over each track's landing and
   entry candidates picks `(s, landing, exit, family, archetype)` for every track so the summed
   transition cost (planner.exit_score + tension-transfer adjustment + cut penalty + learned cost)
   is minimal. Exact for that cost.
2. `optimize_order` - simulated annealing over the running order (optionally choosing a subset of
   a bigger crate) against a rich transition-aware cost: tempo, directional Camelot storytelling,
   cross-track perceptual arousal, groove continuity, wordplay hooks, same-artist spacing,
   3-track anti-whipsaw BPM momentum, and 3-5 track emotional mini-waves (Build -> Singalong ->
   Peak Drop -> Breather).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .. import rbcore
from .audio import find_wordplay_pairs
from .features import DROP_ROLES, EMO_AROUSAL, EMO_VALENCE, ROW_BASS, ROW_VOCAL, TrackFeatures, find_drops
from .planner import (ExtraCost, PlanInputs, _blend_allowed, _edm_tension_adjustment, _infer_cut_archetype,
                      camelot_ok, exit_score, first_land, overlap_for, refine_landing, tempo_gap)

INF = float("inf")


# ----------------------------------------------------------------------------- points (fixed order)
def landing_candidates(f: TrackFeatures, prof: dict, fixed: Optional[int], hint: Optional[int], k: int = 4) -> list[int]:
    if fixed:
        return [int(fixed)]
    edm = bool(prof.get("edm_mode", False))
    cands: list[int] = []
    base = refine_landing(f, int(hint or first_land(f, prof["landing"]["default_bar"], edm_mode=edm)), prof)
    cands.append(base)
    if hint:
        cands.append(int(hint))
    if edm and f.deep and (f.deep.get("ml_struct") or {}).get("drop_priors"):
        for dp in f.deep["ml_struct"]["drop_priors"]:
            db_bar = int(dp["bar"])
            if db_bar not in cands and db_bar <= f.n_bars - prof["play"]["min_bars_after_landing"] - 2:
                cands.append(db_bar)
    for d in find_drops(f, top=k * 2):
        if d["bar"] not in cands and d["bar"] <= f.n_bars - prof["play"]["min_bars_after_landing"] - 2:
            cands.append(d["bar"])
    return [c for c in cands if 1 <= c <= f.n_bars][:k]


def exit_choices(fa: TrackFeatures, fb: TrackFeatures, La: int, Lb: int, sA: int, prof: dict,
                 forced_family: Optional[str], pinned_exit: Optional[int], extra: Optional[ExtraCost],
                 pinned_entry_b: Optional[int] = None) -> list[tuple[float, int, str, int, int, str]]:
    """Every allowed `(cost, E, family, overlap, sB, archetype)`; matches `planner.plan_cost`."""
    edm = bool(prof.get("edm_mode", False))
    ov = overlap_for(fb, Lb, prof)
    tempo = tempo_gap(fa.bpm, fb.bpm, prof["tempo"]["half_double_time"]) <= prof["tempo"]["blend_max_pct"] / 100
    fams = [forced_family] if forced_family else (["blend", "cut"] if tempo else ["cut"])
    Es = [pinned_exit] if pinned_exit else range(La + prof["play"]["min_bars_after_landing"], fa.n_bars - 1)
    if edm:
        max_ru = int(prof["play"].get("max_runup_bars", 24))
        cut_entries = ([{"s": int(pinned_entry_b), "archetype": _infer_cut_archetype(fb, int(pinned_entry_b), Lb, max_ru)}]
                       if pinned_entry_b else fb.entry_points_for(Lb, max_runup_bars=max_ru))
    else:
        cut_entries = [{"s": int(pinned_entry_b or Lb), "archetype": "drop_swap"}]

    out = []
    for fam in fams:
        for E in Es:
            if fam == "blend":
                if not forced_family and not _blend_allowed(fa, fb, E, Lb, ov, prof):
                    continue
                sB = int(pinned_entry_b) if pinned_entry_b else max(1, Lb - ov)
                eff_ov = max(1, Lb - sB) if pinned_entry_b else ov
                sc = exit_score(fa, La, E, eff_ov, "blend", sA, prof, mins=-1e9)
                if sc is None:
                    if not pinned_exit:
                        continue
                    sc = 5.0
                if edm:
                    sc += _edm_tension_adjustment(fa, fb, La, E, sB, Lb, "blend", "progressive_blend", eff_ov, prof)
                if extra is not None:
                    sc += extra(fa, fb, La, Lb, "blend", E, eff_ov)
                out.append((float(sc), int(E), "blend", eff_ov, int(sB), "progressive_blend"))
            else:
                base_sc = exit_score(fa, La, E, ov, "cut", sA, prof, mins=-1e9)
                if base_sc is None:
                    if not pinned_exit:
                        continue
                    base_sc = 5.0
                if tempo:
                    base_sc += prof["blend"]["prefer_blend_bonus"]
                for ent in cut_entries:
                    sB = int(ent["s"])
                    arch = ent["archetype"]
                    sc = base_sc
                    if edm:
                        sc += _edm_tension_adjustment(fa, fb, La, E, sB, Lb, "cut", arch, 0, prof)
                    if extra is not None:
                        sc += extra(fa, fb, La, Lb, "cut", E, 0)
                    out.append((float(sc), int(E), "cut", ov, sB, arch))
    return out


def optimize_points(fs: list[TrackFeatures], inp: PlanInputs, prof: dict, respect_exit_pins: bool = True,
                    extra: Optional[ExtraCost] = None, k_land: int = 4) -> dict:
    """DP over `(track, landing_idx, entry_bar)`. Returns landings/entries/exits/families and exact cost."""
    N = len(fs)
    ids = [f.id for f in fs]
    cand = [landing_candidates(f, prof, inp.landings.get(f.id), inp.hints.get(f.id), k_land) for f in fs]
    # state: (landing index, s_bar_of_track_i) -> (cost, back_key, choice_from_prev)
    best: list[dict] = [{} for _ in range(N)]
    s0 = int(inp.entry_pins.get(ids[0], 1))
    for li, _ in enumerate(cand[0]):
        best[0][(li, s0)] = (0.0, None, None)

    for i in range(N - 1):
        fa, fb = fs[i], fs[i + 1]
        pin = inp.pair_pins.get((ids[i], ids[i + 1])) or {}
        pe = inp.exit_pins.get(ids[i]) if respect_exit_pins else None
        ep_b = inp.entry_pins.get(ids[i + 1])
        for (li, sA), (cost, _, _) in best[i].items():
            La = cand[i][li]
            for lj, Lb in enumerate(cand[i + 1]):
                choices = exit_choices(fa, fb, La, Lb, sA, prof, pin.get("family"), pe, extra, pinned_entry_b=ep_b)
                if not choices:
                    continue
                # Group by resulting `sB` so DP tracks exact start bar of track `i + 1`
                by_sB: dict[int, tuple] = {}
                for ch in choices:
                    sB = ch[4]
                    if sB not in by_sB or ch[0] < by_sB[sB][0]:
                        by_sB[sB] = ch
                for sB, (c, E, fam, ov, _, arch) in by_sB.items():
                    key = (lj, sB)
                    tot = cost + c
                    if key not in best[i + 1] or tot < best[i + 1][key][0]:
                        best[i + 1][key] = (tot, (li, sA), (E, fam, sA, arch))

    if not best[N - 1]:
        # Fallback with relaxed play-length window if one track is an ultra-short/long edit
        if prof["play"]["min_sec"] > 0 or prof["play"].get("min_solo_sec", 0) > 0:
            loose = {**prof, "play": {**prof["play"], "min_sec": 0, "max_sec": 10 ** 6, "min_solo_sec": 0}}
            return optimize_points(fs, inp, loose, respect_exit_pins=respect_exit_pins, extra=extra, k_land=k_land)
        raise ValueError("no feasible plan: every exit was outside the play-length window; try another profile")

    key = min(best[N - 1], key=lambda k: best[N - 1][k][0])
    total = best[N - 1][key][0]
    lands, entries, exits, fams, archs = {}, {}, {}, {}, {}
    for i in range(N - 1, -1, -1):
        li, s_bar = key
        lands[ids[i]] = cand[i][li]
        entries[ids[i]] = int(s_bar)
        _, back, choice = best[i][key]
        if i > 0:
            E, fam, _, arch = choice
            exits[ids[i - 1]] = E
            fams[(ids[i - 1], ids[i])] = fam
            archs[(ids[i - 1], ids[i])] = arch
            key = back
    return {"landings": lands, "entries": entries, "exits": exits, "families": fams, "archetypes": archs,
            "cost": round(float(total), 3), "candidates": {ids[i]: cand[i] for i in range(N)}}


# ----------------------------------------------------------------------------- order
@dataclass
class OrderConstraints:
    opener: Optional[str] = None
    closer: Optional[str] = None
    fixed: dict[str, int] = field(default_factory=dict)         # track -> 1-based position
    adjacent: list[tuple[str, str]] = field(default_factory=list)
    exclude: set[str] = field(default_factory=set)
    include: set[str] = field(default_factory=set)              # must be in the set when choosing a subset
    size: Optional[int] = None                                   # choose this many from the crate
    energy_curve: list[tuple[float, float]] = field(default_factory=list)   # (0..1 position, 0..1 energy)
    bpm_curve: list[tuple[float, float]] = field(default_factory=list)      # (0..1, bpm) optional target
    prefer: list[dict] = field(default_factory=list)            # {ids: [...], region: [x0, x1], weight}
    weights: dict[str, float] = field(default_factory=dict)


DEFAULT_W = {"tempo": 1.0, "key": 1.2, "energy_step": 2.0, "curve": 6.0, "bpm_curve": 0.05, "prefer": 3.0,
             "pin": 1000.0, "down_tempo": 0.5, "same_artist": 2.2, "groove_switch": 1.1, "wordplay_bonus": 1.6}


def _effective_bpm(f: TrackFeatures, half_double: bool) -> float:
    """Fold half-time high-BPM tracks into 84..168; keep breakbeat/4x4 DnB & hardstyle at true peak tempo."""
    b = float(f.bpm or 128.0)
    if half_double and b >= 168.0 and getattr(f, "groove_type", "") == "half_time":
        return b * 0.5
    if half_double and b < 84.0:
        return b * 2.0
    return b


def track_energy(fs: list[TrackFeatures], landings: dict[str, int], edm_mode: bool = False) -> dict[str, float]:
    """0..1 energy per track: perceptual drop arousal (or low+mid) blended with tempo rank."""
    raw = {}
    for f in fs:
        L = landings.get(f.id) or first_land(f, edm_mode=edm_mode)
        if edm_mode and f.emotion is not None and len(f.emotion):
            ar, _, _ = f.emotion_win(L, min(f.n_bars + 1, L + 16))
            raw[f.id] = 0.65 * ar + 0.35 * f.energy(L, L + 8)
        else:
            raw[f.id] = f.energy(L, L + 8)
    vals = np.array(list(raw.values())) if raw else np.zeros(1)
    lo, hi = float(vals.min()), float(vals.max())
    bpms = np.array([f.bpm for f in fs]) if fs else np.zeros(1)
    blo, bhi = float(bpms.min()), float(bpms.max())
    out = {}
    for f in fs:
        e = (raw[f.id] - lo) / (hi - lo) if hi > lo else 0.5
        b = (f.bpm - blo) / (bhi - blo) if bhi > blo else 0.5
        out[f.id] = round(0.65 * e + 0.35 * b if edm_mode else 0.6 * e + 0.4 * b, 4)
    return out


def _interp(curve: list[tuple[float, float]], x: float) -> float:
    pts = sorted(curve)
    if x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0 or 1)
    return pts[-1][1]


def _fast_transition_fit(a: TrackFeatures, b: TrackFeatures, La: int, Lb: int, gap: float, prof: dict) -> float:
    """Fast O(1) structural compatibility estimate between A's exit zone and B's entry/drop zone."""
    bl = prof["tempo"]["blend_max_pct"] / 100.0
    ov = min(16, max(4, Lb - 1))
    # Does A have a strong riser after its first drop to fuel a Drop-Swap into B's punchy drop?
    e_cand = min(a.n_bars - 1, La + 16)
    a_riser = max(a.riser_score(e_cand, 8), a.riser_score(min(a.n_bars - 1, La + 24), 8))
    b_kick = b.kick_win(Lb, min(b.n_bars + 1, Lb + 4))
    drop_swap_fit = -0.85 if (a_riser >= 0.50 and b_kick >= 0.38) else 0.0

    # Can A blend effortlessly into B (bassless build on B + non-clashing vocals)?
    blend_fit = 0.0
    if gap <= bl and Lb > ov:
        av = a.sustained_vocal_win(max(1, e_cand - ov), e_cand)
        bv = b.sustained_vocal_win(Lb - ov, Lb)
        if av < 40 or bv < 40:
            blend_fit = -0.75 if b.win(Lb - ov, Lb, ROW_BASS) < 0.30 else -0.35
        else:
            blend_fit = 0.75  # Both tracks have wall-to-wall vocals!

    # Anthem breakdown entry fit
    entries = b.entry_points_for(Lb, max_runup_bars=16)
    anthem_fit = -0.45 if any(e["archetype"] in ("breakdown_anthem", "cold_vocal_pickup", "pre_drop_vocal") for e in entries) else 0.0
    return min(drop_swap_fit, blend_fit, anthem_fit)


def pair_matrix(fs: list[TrackFeatures], energy: dict[str, float], prof: dict, w: dict,
                landings: Optional[dict[str, int]] = None) -> np.ndarray:
    n = len(fs); M = np.zeros((n, n))
    edm = bool(prof.get("edm_mode", False))
    hd = prof["tempo"]["half_double_time"]; bl = prof["tempo"]["blend_max_pct"] / 100
    fit_w = float((prof.get("order") or {}).get("transition_fit_weight", 0.0))
    lands = {f.id: (landings or {}).get(f.id) or first_land(f, prof["landing"]["default_bar"], edm_mode=edm) for f in fs}
    wordplay = find_wordplay_pairs(fs) if edm else {}

    for i, a in enumerate(fs):
        for j, b in enumerate(fs):
            if i == j:
                M[i, j] = INF; continue
            g = tempo_gap(a.bpm, b.bpm, hd)
            c = w["tempo"] * (g * 100) * (0.5 if g <= bl else 1.0)
            if b.bpm < a.bpm and g > bl:
                c += w["down_tempo"] * g * 100

            _, cam_a = a.key_at_bar(max(1, a.n_bars - 12)) if edm else (a.key, a.camelot)
            _, cam_b = b.key_at_bar(min(b.n_bars, lands[b.id])) if edm else (b.key, b.camelot)
            rel = rbcore.camelot_relation(cam_a, cam_b)
            ks = rel["score"]
            if edm and g > bl and rel["move"] in ("energy_boost_plus2", "semitone_surge_plus7"):
                # Festival key-modulation boost on a drop cut is desirable!
                c -= 0.45
            else:
                c += w["key"] * (3 - ks) * (1.0 if g <= bl else 0.3)

            c += w["energy_step"] * max(0.0, energy[a.id] - energy[b.id] - 0.25)

            if edm:
                # Groove continuity: group 4-on-the-floor house/big-room runs vs half-time bass runs
                if a.groove_type != b.groove_type and {a.groove_type, b.groove_type} == {"four_on_floor", "half_time"}:
                    c += w["groove_switch"] * (1.3 if g <= bl else 0.6)
                # Avoid back-to-back tracks by the exact same artist unless requested
                aa = (a.artist or "").strip().lower()
                ba = (b.artist or "").strip().lower()
                if aa and ba and aa == ba and aa != "synth":
                    c += w["same_artist"]
                # Wordplay hook bonus (shared title / chorus hook word or ARPAbet rhyme pocket)
                if (a.id, b.id) in wordplay:
                    c -= w["wordplay_bonus"]
                ma = ((a.deep or {}).get("ml_struct") or {}).get("outro_embed")
                mb = ((b.deep or {}).get("ml_struct") or {}).get("intro_embed")
                if ma and mb and len(ma) == len(mb):
                    va = np.asarray(ma, dtype=float); vb = np.asarray(mb, dtype=float)
                    sim = float(np.dot(va, vb) / max(1e-8, np.linalg.norm(va) * np.linalg.norm(vb)))
                    c -= 0.55 * (sim - 0.5)
            if fit_w > 0:
                c += fit_w * _fast_transition_fit(a, b, lands[a.id], lands[b.id], g, prof)
            M[i, j] = c
    return M


def optimize_order(fs: list[TrackFeatures], prof: dict, cons: Optional[OrderConstraints] = None,
                   landings: Optional[dict[str, int]] = None, iters: Optional[int] = None, seed: int = 7,
                   start: Optional[list[str]] = None) -> dict:
    cons = cons or OrderConstraints()
    edm = bool(prof.get("edm_mode", False))
    ord_cfg = prof.get("order") or {}
    wave_period = int(ord_cfg.get("wave_period") or 0)
    wave_amp = float(ord_cfg.get("wave_amp") or 0.0)
    anti_whipsaw = float(ord_cfg.get("anti_whipsaw") or 0.0)
    hd = bool(prof["tempo"]["half_double_time"])

    w = DEFAULT_W | cons.weights
    pool = [f for f in fs if f.id not in cons.exclude]
    idx = {f.id: i for i, f in enumerate(pool)}
    energy = track_energy(pool, landings or {}, edm_mode=edm)
    valence = {f.id: float(f.emotion[:, EMO_VALENCE].mean()) if f.emotion is not None and len(f.emotion) else 0.5 for f in pool}
    eff_bpms = [_effective_bpm(f, hd) for f in pool]
    M = pair_matrix(pool, energy, prof, w, landings=landings)
    n_all = len(pool)
    size = min(cons.size or n_all, n_all)
    rng = random.Random(seed)
    prefer = [(set(p["ids"]), p["region"], p.get("weight", 1.0)) for p in cons.prefer]
    # Default festival macro arc when optimizing an EDM drop set without an explicit curve
    default_edm_curve = [(0.0, 0.48), (0.25, 0.65), (0.65, 0.90), (0.88, 0.96), (1.0, 0.78)] if (edm and not cons.energy_curve) else []
    active_curve = cons.energy_curve or default_edm_curve

    def _wave_offset(k: int, n_len: int) -> tuple[float, float]:
        """(energy_offset, target_valence_bias) for 4-track festival wave: Groove -> Singalong -> Peak -> Breather."""
        if wave_period <= 1 or wave_amp <= 0 or k in (0, n_len - 1):
            return 0.0, 0.0
        slot = k % wave_period
        if slot == wave_period - 2:
            return wave_amp, -0.05          # Peak heavy/big-room drop!
        if slot == wave_period - 1:
            return -0.65 * wave_amp, 0.12   # Melodic/uplifting breather to prevent ear fatigue!
        if slot == 1:
            return 0.25 * wave_amp, 0.08    # Vocal singalong build
        return -0.25 * wave_amp, 0.0

    def cost(order: list[int]) -> float:
        n = len(order); c = 0.0
        for x, y in zip(order, order[1:]):
            c += M[x, y]
        # 2nd-order anti-whipsaw BPM momentum (penalises speed up -> sudden slow down -> speed up)
        if anti_whipsaw > 0 and n >= 3:
            for k in range(n - 2):
                d1 = eff_bpms[order[k + 1]] - eff_bpms[order[k]]
                d2 = eff_bpms[order[k + 2]] - eff_bpms[order[k + 1]]
                if d1 * d2 < -9.0:
                    c += anti_whipsaw * min(abs(d1), abs(d2)) * 0.30
        for k, t in enumerate(order):
            pos = k / max(1, n - 1)
            tid = pool[t].id
            if active_curve:
                w_off, val_bias = _wave_offset(k, n) if not cons.energy_curve else (0.35 * _wave_offset(k, n)[0], 0.0)
                target_e = np.clip(_interp(active_curve, pos) + w_off, 0.0, 1.0)
                wt_c = w["curve"] if cons.energy_curve else 3.5
                c += wt_c * (energy[tid] - target_e) ** 2
                if val_bias > 0:
                    c -= 0.6 * val_bias * valence[tid]
            if cons.bpm_curve:
                c += w["bpm_curve"] * abs(pool[t].bpm - _interp(cons.bpm_curve, pos))
            for ids_set, (x0, x1), wt in prefer:
                if tid in ids_set and not (x0 <= pos <= x1):
                    c += w["prefer"] * wt * min(abs(pos - x0), abs(pos - x1))
        # pins (soft but huge, so moves can pass through infeasible states)
        if cons.opener and pool[order[0]].id != cons.opener:
            c += w["pin"]
        if cons.closer and pool[order[-1]].id != cons.closer:
            c += w["pin"]
        where = {pool[t].id: k + 1 for k, t in enumerate(order)}
        for tid, p in cons.fixed.items():
            if where.get(tid) != p:
                c += w["pin"]
        for a, b in cons.adjacent:
            if a not in where or b not in where or where[b] != where[a] + 1:
                c += w["pin"]
        for tid in cons.include:
            if tid not in where:
                c += w["pin"]
        return c

    # initial order: given start, else effective-BPM + energy sorted (with pins placed)
    if start:
        cur = [idx[t] for t in start if t in idx][:size]
    else:
        cur = sorted(range(n_all), key=lambda i: (eff_bpms[i], energy[pool[i].id]))
        must = [idx[t] for t in cons.include | {x for x in (cons.opener, cons.closer) if x} | set(cons.fixed) if t in idx]
        if size < n_all:
            rest = [i for i in cur if i not in must]
            keep = set(must) | set(rest[:max(0, size - len(must))])
            cur = [i for i in cur if i in keep]
    if cons.opener in idx and idx[cons.opener] in cur:
        cur.remove(idx[cons.opener]); cur.insert(0, idx[cons.opener])
    if cons.closer in idx and idx[cons.closer] in cur:
        cur.remove(idx[cons.closer]); cur.append(idx[cons.closer])
    out_pool = [i for i in range(n_all) if i not in cur]
    cur_c = cost(cur)
    best, best_c = list(cur), cur_c
    n = len(cur)
    iters = iters if iters is not None else max(4000, 300 * n)
    T0 = max(1.0, cur_c / max(1, n) * 0.5)
    for it in range(iters):
        T = T0 * (1 - it / iters) + 1e-3
        cand = list(cur); new_pool = out_pool
        r = rng.random()
        if n < 2:
            break
        i, j = sorted(rng.sample(range(n), 2))
        if r < 0.4:
            cand[i:j + 1] = reversed(cand[i:j + 1])          # 2-opt
        elif r < 0.75:
            cand[i], cand[j] = cand[j], cand[i]              # swap
        elif r < 0.9 or not out_pool:
            x = cand.pop(i); cand.insert(j, x)               # move
        else:
            k = rng.randrange(len(out_pool))                 # replace from the crate
            new_pool = list(out_pool); new_pool[k], cand[i] = cand[i], new_pool[k]
        c = cost(cand)
        if c < cur_c or rng.random() < math.exp(-(c - cur_c) / T):
            cur, cur_c, out_pool = cand, c, new_pool
            if c < best_c:
                best, best_c = list(cand), c
    order = [pool[i].id for i in best]
    where = {t: k + 1 for k, t in enumerate(order)}
    violations = []
    if cons.opener and order[0] != cons.opener:
        violations.append("opener")
    if cons.closer and order[-1] != cons.closer:
        violations.append("closer")
    violations += [f"fixed {t}@{p}" for t, p in cons.fixed.items() if where.get(t) != p]
    violations += [f"adjacent {a}->{b}" for a, b in cons.adjacent if where.get(b) != (where.get(a) or -9) + 1]
    violations += [f"include {t}" for t in cons.include if t not in where]
    return {"order": order, "cost": round(float(best_c), 3), "violations": violations,
            "energy": {t: energy[t] for t in order}, "valence": {t: round(valence[t], 3) for t in order},
            "iters": iters}


def order_cost(fs: list[TrackFeatures], order: list[str], prof: dict, cons: Optional[OrderConstraints] = None,
               landings: Optional[dict[str, int]] = None) -> float:
    """Pairwise-model cost of a given order (for comparing against a hand-made one)."""
    cons = cons or OrderConstraints()
    r = optimize_order([f for f in fs if f.id in set(order)], prof, cons, landings, iters=0, start=order)
    return r["cost"]


__all__ = ["optimize_points", "optimize_order", "OrderConstraints", "track_energy", "landing_candidates",
           "order_cost", "camelot_ok"]
