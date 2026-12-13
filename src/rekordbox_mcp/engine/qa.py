"""Transition QA from rekordbox & EDM structural features: catches bad mixes before you hear them.

Flags: vocal stacking, vocal tempo-stretch warble, bass overlap during a blend, groove clash
(4-on-the-floor over half-time), landing on a 1-bar break, weak/kickless landing, dead-air run-up,
mid-chorus exit, short solo window (<25s to switch tracks), riser tension deflation, key clash,
tempo gap too wide to blend, and suspicious / drifting beat grids.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .. import rbcore
from .features import ROW_LOW, ROW_VOCAL, TrackFeatures, check_grid
from .planner import best_transition_choice, camelot_ok, overlap_for, tempo_gap
from .techniques import TECHNIQUES

FEATURE_NAMES = [
    "tempo_gap_pct", "key_score", "key_clash", "blend", "overlap_bars",
    "a_vocal", "b_vocal", "vocal_stack", "bass_overlap",
    "a_exit_strength", "b_land_strength", "b_land_on_break", "b_flat",
    "a_play_dev", "exit_off_phrase", "bpm_delta_abs",
    "solo_sec", "a_riser", "b_kick_punch", "mid_chorus_cut", "dead_air_runup", "groove_clash",
] + [f"tech_{t}" for t in TECHNIQUES]

RISK_WEIGHTS = {
    "vocal_stack": 3.0, "lyric_clash": 2.8, "vocal_warble": 2.5, "bass_overlap": 2.0, "groove_clash": 2.5,
    "b_land_on_break": 3.0, "weak_landing": 2.0, "b_flat": 1.5, "dead_air_runup": 2.8,
    "mid_chorus_cut": 2.4, "short_solo_window": 2.2, "tension_deflation": 2.2,
    "key_clash": 1.5, "tempo_too_wide_for_blend": 3.0, "exit_off_phrase": 1.0, "grid_suspect": 2.5,
}


def transition_features(fa: TrackFeatures, fb: TrackFeatures, La: int, Lb: int, E: int, family: str, overlap: int,
                        technique: Optional[str], prof: dict, sA: Optional[int] = None,
                        sB: Optional[int] = None) -> dict:
    o = overlap or 0
    gap = tempo_gap(fa.bpm, fb.bpm, prof["tempo"]["half_double_time"]) * 100
    kscore, _ = rbcore.key_compatibility(_key_name(fa), _key_name(fb))
    av = fa.win(E - max(o, 4), E, ROW_VOCAL)
    b_start = sB if sB is not None else (max(1, Lb - o) if family == "blend" else Lb)
    bv = fb.win(b_start, max(b_start + 1, Lb if b_start < Lb else Lb + 4), ROW_VOCAL)
    if family == "blend" and o:
        bass = float(np.mean([min(fa.row(min(E - o + i, fa.n_bars))[ROW_LOW], fb.row(max(1, Lb - o + i))[ROW_LOW])
                              for i in range(o)])) / 100
    else:
        bass = 0.0
    sA = sA if sA is not None else La
    play = (E - sA) * fa.bar_sec
    solo = ((E - o if family == "blend" else E) - La) * fa.bar_sec
    s_b = fb.strength
    g_clash = int(family == "blend" and {fa.groove_type, fb.groove_type} == {"four_on_floor", "half_time"}
                  and fa.kick_win(E - max(o, 4), E) >= 0.25 and fb.kick_win(b_start, Lb) >= 0.25)
    feats = {
        "tempo_gap_pct": round(gap, 2), "key_score": kscore, "key_clash": int(not camelot_ok(fa.camelot, fb.camelot)),
        "blend": int(family == "blend"), "overlap_bars": o, "a_vocal": round(av / 100, 3), "b_vocal": round(bv / 100, 3),
        "vocal_stack": int(family == "blend" and av >= prof["blend"]["vocal_stack_pct"]
                           and bv >= prof["blend"]["vocal_stack_pct"]),
        "bass_overlap": round(bass, 3),
        "a_exit_strength": round(float(fa.strength[min(E, len(fa.strength) - 1)]), 3),
        "b_land_strength": round(float(s_b[min(Lb, len(s_b) - 1)]), 3),
        "b_land_on_break": int(fb.is_break(Lb)),
        "b_flat": int(_flat(fb)),
        "a_play_dev": round(abs(play - prof["play"]["target_sec"]) / prof["play"]["target_sec"], 3),
        "exit_off_phrase": int((E - La) % prof["phrase_bars"] != 0 and fa.strength[min(E, len(fa.strength) - 1)] < 0.6),
        "bpm_delta_abs": round(abs(fb.bpm - fa.bpm), 2),
        "solo_sec": round(float(solo), 1),
        "a_riser": round(fa.riser_score(E, 8), 2),
        "b_kick_punch": round(fb.kick_win(Lb, min(fb.n_bars + 1, Lb + 4)), 2),
        "mid_chorus_cut": int(fa.is_mid_chorus(E)),
        "dead_air_runup": int(b_start < Lb and fb.is_dead_air(b_start, Lb)),
        "groove_clash": g_clash,
    }
    for t in TECHNIQUES:
        feats[f"tech_{t}"] = int(technique == t)
    return feats


def _key_name(f: TrackFeatures) -> Optional[str]:
    return f.key


def _flat(f: TrackFeatures) -> bool:
    """Mid-mood pop with no strong section change: drop detection is unreliable, check by ear."""
    s = f.strength
    return bool(f.mood == "mid" and (np.sort(s)[::-1][:3].mean() if len(s) else 0) < 0.6)


def flags_for(feats: dict, fa: TrackFeatures, fb: TrackFeatures, Lb: int, prof: dict, grids: bool = True,
              sB: Optional[int] = None, E: Optional[int] = None) -> list[dict]:
    out = []
    edm = bool(prof.get("edm_mode", False))

    def add(code: str, msg: str) -> None:
        out.append({"code": code, "weight": RISK_WEIGHTS.get(code, 1.0), "message": msg})

    if feats["vocal_stack"]:
        add("vocal_stack", "both tracks sing through the blend; cut or filter instead")
    # Timestamped lyric-on-lyric collision quote when synced lyrics are available
    if feats["blend"] and E is not None and feats["overlap_bars"] > 0 and (fa.deep or fb.deep):
        from .overlay import _words_in_window, bar_pos_to_sec
        ov = int(feats["overlap_bars"])
        b_start_bar = int(sB) if sB is not None else max(1, Lb - ov)
        for k in range(ov):
            ba, bb = E - ov + k, b_start_bar + k
            if 1 <= ba <= fa.n_bars and 1 <= bb <= fb.n_bars:
                la = _words_in_window(fa.deep, bar_pos_to_sec(fa, float(ba)), bar_pos_to_sec(fa, float(ba + 1)))
                lb = _words_in_window(fb.deep, bar_pos_to_sec(fb, float(bb)), bar_pos_to_sec(fb, float(bb + 1)))
                if la and lb:
                    add("lyric_clash", f'clashing lyrics at A bar {ba} ("{la[:30]}") over B bar {bb} ("{lb[:30]}")')
                    break
    voc_lim = prof["tempo"].get("blend_max_vocal_pct", prof["tempo"]["blend_max_pct"])
    if feats["blend"] and feats["tempo_gap_pct"] > voc_lim and (feats["a_vocal"] >= 0.4 or feats["b_vocal"] >= 0.4):
        add("vocal_warble", f"tempo stretch {feats['tempo_gap_pct']}% over vocals may warble; echo or cut instead")
    if feats["bass_overlap"] > 0.5:
        add("bass_overlap", f"both basslines run through the overlap ({feats['bass_overlap']:.0%}); cut Deck 2 LOW to 7 o'clock until OUT DONE")
    if feats.get("groove_clash"):
        add("groove_clash", f"{fa.groove_type} drums clash with {fb.groove_type} drums in a blend; switch to a drop cut or echo")
    if feats["b_land_on_break"]:
        add("b_land_on_break", f"bar {Lb} of {fb.title} is a 1-bar break; the drop is probably bar {Lb + 1}")
    if feats["b_land_strength"] < 0.3:
        add("weak_landing", f"{fb.title} barely changes at bar {Lb}; check the landing by ear")
    if feats.get("dead_air_runup"):
        add("dead_air_runup", f"{fb.title}'s run-up before bar {Lb} has near-silence; enter closer to the drop")
    if edm and feats.get("mid_chorus_cut"):
        sliced = ""
        if E is not None and fa.deep and E in set(fa.deep.get("lyrics_mid_sentence") or []):
            from .overlay import _words_in_window, bar_pos_to_sec
            w_slice = _words_in_window(fa.deep, bar_pos_to_sec(fa, float(E)) - 0.5, bar_pos_to_sec(fa, float(E)) + 0.8)
            if w_slice:
                sliced = f' (slices "{w_slice[:36]}")'
        add("mid_chorus_cut", f"{fa.title} exits mid-chorus/hook{sliced}; consider letting the phrase finish")
    if edm and feats.get("solo_sec", 99) < 24:
        add("short_solo_window", f"{fa.title} plays solo for only {feats['solo_sec']:.0f}s — very tight to switch decks")
    if edm and not feats["blend"] and sB is not None and sB < Lb - 2 and feats.get("a_riser", 0) >= 0.65:
        add("tension_deflation", f"{fa.title} builds a strong riser into a quiet breakdown; drop-swap straight onto bar {Lb} instead")
    if feats["b_flat"]:
        add("b_flat", f"{fb.title} is flat mid-mood pop; landing picks are least certain")
    if feats["key_clash"] and (feats["blend"] or not edm):
        add("key_clash", f"keys clash ({fa.camelot} into {fb.camelot}); keep the overlap short or filtered")
    if feats["blend"] and feats["tempo_gap_pct"] > prof["tempo"]["blend_max_pct"]:
        add("tempo_too_wide_for_blend", f"tempo gap {feats['tempo_gap_pct']}% is too wide to blend")
    if feats["exit_off_phrase"]:
        add("exit_off_phrase", "A leaves off its phrase grid and not on a section change")
    if grids:
        for f in (fa, fb):
            g = check_grid(f)
            if g["suspicious"]:
                add("grid_suspect", f"{f.title}: {g['advice']}")
            elif edm and g.get("piecewise_offsets"):
                seg = g["piecewise_offsets"][0]
                add("grid_suspect", f"{f.title}: mid-song beat-phase shift ({seg['beat_offset']} beats) from bar {seg['from_bar']}")
    return out


def risk(flags: list[dict], feats: dict) -> float:
    return round(sum(f["weight"] for f in flags) + feats["tempo_gap_pct"] / 10, 2)


def transition_report(fa: TrackFeatures, fb: TrackFeatures, La: int, Lb: int, prof: dict,
                      E: Optional[int] = None, family: Optional[str] = None, technique: Optional[str] = None) -> dict:
    """Best way from A (landing La) into B (landing Lb), its features, QA flags and risk."""
    sA = max(1, La - 8)
    res = best_transition_choice(fa, fb, La, Lb, sA, prof)
    ov = overlap_for(fb, Lb, prof)
    sB = Lb
    arch = "drop_swap"
    if res is not None:
        ov = res["overlap"]
        sB = res["sB"]
        arch = res["archetype"]
    if E is None:
        E, family = (res["E"], res["family"]) if res else (min(La + 16, fa.n_bars), "cut")
    family = family or (res["family"] if res else "cut")
    feats = transition_features(fa, fb, La, Lb, E, family, ov if family == "blend" else 0, technique, prof, sA, sB=sB)
    fl = flags_for(feats, fa, fb, Lb, prof, sB=sB, E=E)
    return {
        "a": {"id": fa.id, "title": fa.title, "bpm": fa.bpm, "camelot": fa.camelot,
              "groove": fa.groove_type, "landing": La},
        "b": {"id": fb.id, "title": fb.title, "bpm": fb.bpm, "camelot": fb.camelot,
              "groove": fb.groove_type, "entry": sB, "landing": Lb, "pickup_ms": fb.pickup_offset_ms(sB)},
        "family": family, "archetype": arch, "a_exit": E, "overlap": ov if family == "blend" else 0,
        "cost": round(float(res["cost"]), 3) if res else None, "features": feats, "flags": fl,
        "risk": risk(fl, feats),
    }
