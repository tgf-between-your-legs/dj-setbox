"""Studio DSP (`python-stretch` Signalsmith + Spotify `pedalboard`) and Option C Stem-Cut Playlist Builder.

Option C eliminates live 4-stem pad juggling on a controller by pre-rendering lossless `.flac`
playlist edits into `D:/dj-setbox/edits/plan-<id>/`:
* **Option A (`clean_intro`)**: For standard 2-deck blends where Track B's incoming run-up has
  clashing drums/bass (or colliding vocals), writes `Track B [Stem-Clean Intro].flac` with the
  clashing stem(s) cleanly stripped ONLY during `[b_in .. b_land]` and restored to the untouched
  original master on the drop (`b_land`).
* **Option B (`bridge_mashup`)**: Automatically triggered for wordplay pairs, tight vocal-over-riser
  drop-swaps, >5% vocal BPM jumps, or 4x4/half-time groove switches. Pre-bakes Track A + stem
  choreography + Track B into a single `Track A x Track B [Setbox Bridge].flac` with multi-segment
  `<TEMPO>` beatgrids, green `MIX IN`, magenta `DROP` cues, red `MIX OUT`, and manual orange Pad D
  safety loops (zero `ActiveLoop=1`).
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .. import paths
from .exporters import ExportCue, ExportSet, ExportTrack, EXPORTERS
from .features import ROW_BASS, ROW_VOCAL, TrackFeatures
from .stems import decode_stereo, separate_track_stems, stem_cache_path, write_audio_stereo

STUDIO_SR = 44100


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")[:48] or "track"


# ----------------------------------------------------------------------------- Studio DSP (Signalsmith + Pedalboard)
def studio_stretch_stereo(stereo: np.ndarray, sr: int = STUDIO_SR, rate: float = 1.0,
                          semitones: float = 0.0) -> np.ndarray:
    """High-fidelity polyphonic stereo time-stretch (`rate = target_bpm / source_bpm`) via Signalsmith Stretch."""
    if stereo.ndim == 1:
        stereo = np.vstack([stereo, stereo])
    n_in = stereo.shape[1]
    if n_in == 0 or (abs(rate - 1.0) < 0.002 and abs(semitones) < 0.01):
        return stereo.astype(np.float32)

    expected_n = max(1, int(round(n_in / max(0.25, rate))))
    try:
        import python_stretch as ps  # type: ignore
        stretch = ps.Signalsmith.Stretch()
        stretch.preset(stereo.shape[0], sr)
        stretch.timeFactor = float(rate)
        if abs(semitones) >= 0.01:
            stretch.setTransposeSemitones(float(semitones))
        # Pad tail by inputLatency + outputLatency so transient attacks at t=0 and end aren't truncated
        pad_n = int(getattr(stretch, "inputLatency", lambda: 1024)() + getattr(stretch, "outputLatency", lambda: 1024)())
        padded = np.pad(stereo.astype(np.float32), ((0, 0), (0, max(1024, pad_n))))
        out = stretch.process(padded)
        lat_out = int(round(getattr(stretch, "outputLatency", lambda: 0)()))
        out = out[:, lat_out:] if lat_out < out.shape[1] else out
        if out.shape[1] >= expected_n:
            return out[:, :expected_n].astype(np.float32)
        return np.pad(out, ((0, 0), (0, expected_n - out.shape[1]))).astype(np.float32)
    except Exception:
        from .audio import phase_vocoder_stretch
        ch0 = phase_vocoder_stretch(stereo[0], rate)
        ch1 = phase_vocoder_stretch(stereo[1], rate)
        m = min(len(ch0), len(ch1))
        res = np.vstack([ch0[:m], ch1[:m]])
        if res.shape[1] >= expected_n:
            return res[:, :expected_n].astype(np.float32)
        return np.pad(res, ((0, 0), (0, expected_n - res.shape[1]))).astype(np.float32)


def apply_pedalboard_fx(stereo: np.ndarray, sr: int = STUDIO_SR, hp_hz: float = 0.0, lp_hz: float = 0.0,
                        low_shelf_db: float = 0.0, reverb_wet: float = 0.0, delay_sec: float = 0.0,
                        delay_mix: float = 0.0, limit_db: Optional[float] = None) -> np.ndarray:
    """Run C++ JUCE `pedalboard` studio filters, reverb wash, tempo delay, and true-peak limiting."""
    if stereo.shape[1] == 0:
        return stereo
    try:
        import pedalboard as pb  # type: ignore
        chain = []
        if hp_hz > 22.0:
            chain.append(pb.HighpassFilter(cutoff_frequency_hz=float(hp_hz)))
        if 40.0 < lp_hz < sr * 0.48:
            chain.append(pb.LowpassFilter(cutoff_frequency_hz=float(lp_hz)))
        if abs(low_shelf_db) >= 0.25:
            chain.append(pb.LowShelfFilter(cutoff_frequency_hz=175.0, gain_db=float(low_shelf_db), q=0.75))
        if delay_sec > 0.02 and delay_mix > 0.01:
            chain.append(pb.Delay(delay_seconds=float(delay_sec), feedback=0.48, mix=float(delay_mix)))
        if reverb_wet > 0.01:
            chain.append(pb.Reverb(room_size=0.78, damping=0.42, wet_level=float(reverb_wet), dry_level=1.0 - 0.35 * float(reverb_wet)))
        if limit_db is not None:
            chain.append(pb.Limiter(threshold_db=float(limit_db), release_ms=65.0))
        if not chain:
            return stereo
        board = pb.Pedalboard(chain)
        return board(stereo.astype(np.float32), sr).astype(np.float32)
    except Exception:
        from .audio import _fft_eq
        low_lin = 10.0 ** (low_shelf_db / 20.0) if abs(low_shelf_db) >= 0.25 else 1.0
        c0 = _fft_eq(stereo[0], sr, low_gain=low_lin, hp_hz=hp_hz, lp_hz=lp_hz)
        c1 = _fft_eq(stereo[1], sr, low_gain=low_lin, hp_hz=hp_hz, lp_hz=lp_hz)
        out = np.vstack([c0, c1])
        if limit_db is not None:
            ceil = 10.0 ** (limit_db / 20.0)
            pk = float(np.abs(out).max()) or 1.0
            if pk > ceil:
                out = out * (ceil / pk)
        return out.astype(np.float32)


def pedalboard_filter_sweep(stereo: np.ndarray, sr: int, hp_start: float = 0.0, hp_end: float = 0.0,
                            lp_start: float = 0.0, lp_end: float = 0.0) -> np.ndarray:
    """Smooth chunked JUCE filter automation sweep across `stereo`."""
    n = stereo.shape[1]
    if n == 0 or (hp_start <= 20 and hp_end <= 20 and lp_start <= 40 and lp_end <= 40):
        return stereo
    blk = 4096
    hop = 2048
    win = np.hanning(blk).astype(np.float32)
    acc = np.zeros((2, n + blk), dtype=np.float32)
    wsum = np.zeros(n + blk, dtype=np.float32)
    padded = np.pad(stereo, ((0, 0), (0, blk)))
    n_steps = max(1, (n + hop - 1) // hop)
    for k in range(n_steps):
        u = k / max(1, n_steps - 1)
        hp = hp_start * ((max(hp_end, 18.0) / max(hp_start, 18.0)) ** u) if (hp_start > 20 or hp_end > 20) else 0.0
        lp = lp_start * ((max(lp_end, 90.0) / max(lp_start, 90.0)) ** u) if (lp_start > 40 or lp_end > 40) else 0.0
        seg = apply_pedalboard_fx(padded[:, k * hop:k * hop + blk], sr, hp_hz=hp, lp_hz=lp)
        acc[:, k * hop:k * hop + blk] += seg * win[None, :]
        wsum[k * hop:k * hop + blk] += win ** 2
    nz = wsum > 1e-6
    acc[:, nz] /= wsum[nz]
    return acc[:, :n].astype(np.float32)


def match_loudness_gain(target: np.ndarray, reference: np.ndarray, max_db: float = 5.5) -> float:
    """Compute linear gain factor matching `target`'s active RMS loudness to `reference` (clamped +-max_db)."""
    def _active_rms(x: np.ndarray) -> float:
        m = x.mean(axis=0) if x.ndim == 2 else x
        if len(m) < 1024:
            return 0.1
        hop = 2048
        vals = np.array([float(np.sqrt(np.mean(m[i:i + hop] ** 2))) for i in range(0, len(m) - hop, hop)])
        loud = vals[vals > np.percentile(vals, 35)] if len(vals) else vals
        return float(np.mean(loud)) if len(loud) else 0.1

    ra = _active_rms(reference)
    rb = _active_rms(target)
    if ra <= 1e-5 or rb <= 1e-5:
        return 1.0
    db = 20.0 * math.log10(ra / rb)
    db_clamped = max(-max_db, min(max_db, db))
    return float(10.0 ** (db_clamped / 20.0))


# ----------------------------------------------------------------------------- Option C Router
def classify_transition_edit(fa: TrackFeatures, fb: TrackFeatures, tx: dict[str, Any],
                             prof: dict, wordplay_pairs: Optional[dict] = None,
                             mode: str = "option_c",
                             stem_prefs: Optional[dict[str, dict]] = None) -> dict[str, Any]:
    """Decide whether transition `fa -> fb` stays `'native'`, gets `'board_word_loop'`,
    gets Option A (`'clean_intro'`), or gets Option B (`'bridge_mashup'`)."""
    from .audio import is_local_audio
    if not (is_local_audio(fa.folder_path) and is_local_audio(fb.folder_path)):
        return {"action": "native", "reason": "streamed or missing local audio"}
    if mode == "none":
        return {"action": "native", "reason": "edits disabled"}

    fam = str(tx.get("family") or "cut")
    tech = str(tx.get("technique") or "cut")
    ov = int(tx.get("overlap") or 0)
    out_done = int(tx["out_done"])
    b_in = int(tx.get("b_in") or tx["b_land"])
    b_land = int(tx["b_land"])
    gap_pct = float(tx.get("gap_pct") or abs(fb.bpm - fa.bpm) / max(1.0, fa.bpm) * 100.0)
    voc_max_pct = float((prof.get("tempo") or {}).get("blend_max_vocal_pct", 2.8))

    is_wp = bool(wordplay_pairs and (fa.id, fb.id) in wordplay_pairs)
    wp_words = (wordplay_pairs or {}).get((fa.id, fb.id)) or []

    a_voc = fa.sustained_vocal_win(max(1, out_done - max(ov, 8)), out_done)
    b_voc = fb.sustained_vocal_win(b_in, max(b_in + 1, b_land))
    b_bass = fb.win(b_in, max(b_in + 1, b_land), ROW_BASS) if b_in < b_land else 0.0
    b_kick = fb.kick_win(b_in, max(b_in + 1, b_land)) if b_in < b_land else 0.0
    groove_flip = {fa.groove_type, fb.groove_type} == {"four_on_floor", "half_time"}

    b_pref = (stem_prefs or {}).get(fb.id) or {}
    if b_pref.get("mode") == "original" and mode in ("board_first", "option_a"):
        return {"action": "native", "reason": "Track B pinned to original audio"}
    if b_pref.get("mode") == "force_clean" and b_in < b_land:
        return {
            "action": "clean_intro",
            "strip_stems": list(b_pref.get("strip_stems") or ["drums", "bass"]),
            "reason": "Track B manually pinned to Stem-Clean Intro",
        }

    # Board-First mode: ZERO 2-in-1 mashups — you perform every mix live on your controller!
    # Wordplay pairs get a Saved Hot Loop pad (`Pad E`) on Track A + pickup-snapped `Pad A` on Track B;
    # Stem-clashing blends get a single-track `[Stem-Clean Intro]` (`Option A`) on Track B only!
    if mode == "board_first":
        shared_hooks = [str(w) for w in wp_words if w and w != "pinned_wordplay"]
        if is_wp and shared_hooks:
            return {
                "action": "board_word_loop",
                "loop_word": shared_hooks[0],
                "reason": f"Board Pad E 1-beat word loop ('{shared_hooks[0]}') on Track A + pickup Pad A on Track B",
            }
        if fam == "blend" and b_in < b_land:
            if a_voc >= 38 and b_voc >= 38:
                return {
                    "action": "clean_intro",
                    "strip_stems": ["vocals", "bass"] if b_bass >= 0.20 else ["vocals"],
                    "reason": f"Strips Track B's clashing intro vocals in bars {b_in}..{b_land - 1} for clean 2-deck blending",
                }
            if b_bass >= 0.22 or b_kick >= 0.20:
                return {
                    "action": "clean_intro",
                    "strip_stems": ["drums", "bass"] if b_kick >= 0.25 else ["bass"],
                    "reason": f"Strips Track B's clashing intro {'drums+bass' if b_kick >= 0.25 else 'bass'} in bars {b_in}..{b_land - 1}",
                }
        return {"action": "native", "reason": "clean for live 2-deck board play"}

    if mode == "option_a":
        if fam == "blend" and b_in < b_land and (b_bass >= 0.22 or b_kick >= 0.22 or (a_voc >= 38 and b_voc >= 38)):
            return {"action": "clean_intro", "reason": "Option A forced: strip clashing intro stems in Track B"}
        return {"action": "native", "reason": "clean cut or already sparse intro"}

    # Option B (`bridge_mashup`) triggers in Option C / Option B mode:
    if is_wp:
        return {
            "action": "bridge_mashup",
            "bridge_style": "wordplay_handoff",
            "reason": f"Wordplay bridge ({', '.join(str(w) for w in wp_words[:3])}): locks sub-beat vocal handoff hands-free",
        }
    if tech in ("dropswap", "fakeout") and a_voc >= 35 and fa.riser_score(out_done, 8) >= 0.40:
        return {
            "action": "bridge_mashup",
            "bridge_style": "vocal_over_riser_dropswap",
            "reason": "Floats Track A's isolated vocal hook over Track B's riser/drop-swap hands-free",
        }
    if fam == "blend" and a_voc >= 40 and b_voc >= 40:
        return {
            "action": "bridge_mashup",
            "bridge_style": "vocal_stem_duet_fix",
            "reason": "Resolves overlapping lead vocals by muting Track B's early vocal until Track A finishes",
        }
    if (gap_pct > voc_max_pct and (a_voc >= 35 or b_voc >= 35) and gap_pct <= 12.0) or (fam == "blend" and groove_flip):
        return {
            "action": "bridge_mashup",
            "bridge_style": "tempo_groove_bridge",
            "reason": f"Pre-bakes {gap_pct:.1f}% BPM / groove bridge with Signalsmith Stretch + stem isolation",
        }
    if mode == "option_b":
        return {"action": "native", "reason": "standard 2-deck transition"}

    # Option A (`clean_intro`) for normal blends where B's incoming run-up has drums/bass clutter:
    if fam == "blend" and ov >= 4 and b_in < b_land and (b_bass >= 0.22 or b_kick >= 0.20):
        return {
            "action": "clean_intro",
            "strip_stems": ["drums", "bass"] if b_kick >= 0.25 else ["bass"],
            "reason": f"Strips Track B's incoming {'drums+bass' if b_kick >= 0.25 else 'bass'} in bars {b_in}..{b_land - 1} for zero-EQ mixing",
        }
    return {"action": "native", "reason": "already clean for standard 2-deck mixing"}


# ----------------------------------------------------------------------------- Option A & B Audio Renderers
def render_option_a_clean_intro(fb: TrackFeatures, b_in_bar: int, b_land_bar: int, out_path: Path,
                                strip_stems: tuple[str, ...] = ("drums", "bass"),
                                stem_quality: str = "pro", sr: int = STUDIO_SR) -> dict[str, Any]:
    """Render Track B identical to its original master EXCEPT `[b_in .. b_land]`, where `strip_stems`
    are attenuated/filtered out and smoothly restored over the final 2 beats into the drop at `b_land`."""
    master, sr = decode_stereo(Path(fb.folder_path), target_sr=sr)
    sep = separate_track_stems(fb.id, Path(fb.folder_path), quality=stem_quality, sr=sr)
    stems = {s: decode_stereo(sep["paths"][s], target_sr=sr)[0] for s in ("vocals", "drums", "bass", "other")}

    n_tot = master.shape[1]
    for s in stems:
        if stems[s].shape[1] < n_tot:
            stems[s] = np.pad(stems[s], ((0, 0), (0, n_tot - stems[s].shape[1])))
        else:
            stems[s] = stems[s][:, :n_tot]

    t0 = max(0.0, (fb.time_at(max(1, b_in_bar)) or 0.0) - 0.5 * fb.bar_sec)
    t_drop = fb.time_at(min(fb.n_bars, b_land_bar)) or (t0 + 8 * fb.bar_sec)
    i0 = max(0, min(n_tot - 1, int(round(t0 * sr))))
    i1 = max(i0 + 1, min(n_tot, int(round(t_drop * sr))))

    # Subtract `strip_stems` cleanly inside `[i0 .. i1]` with 1-beat entry fade and 2-beat pre-drop riser swell!
    win_len = i1 - i0
    cut_env = np.ones(win_len, dtype=np.float32)
    fade_in_n = min(win_len // 3, int(round(fb.beat_sec * sr)))
    ramp_drop_n = min(win_len // 2, int(round(2.0 * fb.beat_sec * sr)))
    if fade_in_n > 1:
        cut_env[:fade_in_n] = np.linspace(0.0, 1.0, fade_in_n, dtype=np.float32)
    if ramp_drop_n > 1:
        cut_env[-ramp_drop_n:] = np.linspace(1.0, 0.0, ramp_drop_n, dtype=np.float32)

    edited = master.copy()
    removed = np.zeros((2, win_len), dtype=np.float32)
    for s_name in strip_stems:
        if s_name in stems:
            removed += stems[s_name][:, i0:i1]
    # Remove 92% of clashing drums/bass in the blend window -> Track B enters silky-clean, then 100% original drop slams!
    edited[:, i0:i1] = master[:, i0:i1] - 0.92 * removed * cut_env[None, :]
    edited = apply_pedalboard_fx(edited, sr=sr, limit_db=-0.4)

    written = write_audio_stereo(out_path, edited, sr=sr)
    return {
        "path": str(written),
        "kind": "option_a_clean_intro",
        "track_id": fb.id,
        "stripped_stems": list(strip_stems),
        "clean_window_sec": [round(t0, 2), round(t_drop, 2)],
        "duration_sec": round(n_tot / float(sr), 2),
        "bpm": fb.bpm,
        "first_beat_sec": round(float(fb.times[0]) if len(fb.times) else 0.0, 3),
    }


def render_option_b_bridge(fa: TrackFeatures, fb: TrackFeatures, plan_a: dict[str, Any], plan_b: dict[str, Any],
                           tx: dict[str, Any], out_path: Path, bridge_style: str = "vocal_over_riser_dropswap",
                           loop_bars: int = 4, stem_quality: str = "pro", sr: int = STUDIO_SR) -> dict[str, Any]:
    """Pre-bake Track A + stem-choreographed transition + Track B into one lossless hands-free playlist track!

    Structure of rendered bridge track:
    1. Track A solo from max(1, sA - 4) up to `a_mix_start` (untouched Track A master at `fa.bpm`).
    2. Stem-choreographed transition zone:
       - Track A's `vocals` (+ filtered `other` pad) ride cleanly over Track B's time-aligned `other`+`drums`
         riser/buildup, with Track A's `drums`+`bass` faded out so zero low-end or groove clash occurs!
       - On `b_land`, Track A's vocals echo/wash out while Track B's 100% full master drop slams in!
    3. Track B solo from `b_land` through `eB + 8` tail bars (at `fb.bpm`, loudness-matched to Track A),
       with pre-computed `<TEMPO>` segments, green `MIX IN`, magenta `DROP 1` & `DROP 2`, red `MIX OUT`,
       and manual orange Pad D safety loop `loop_bars` before `MIX OUT`!
    """
    master_a, sr = decode_stereo(Path(fa.folder_path), target_sr=sr)
    master_b, sr = decode_stereo(Path(fb.folder_path), target_sr=sr)
    sep_a = separate_track_stems(fa.id, Path(fa.folder_path), quality=stem_quality, sr=sr)
    sep_b = separate_track_stems(fb.id, Path(fb.folder_path), quality=stem_quality, sr=sr)
    stems_a = {s: decode_stereo(sep_a["paths"][s], target_sr=sr)[0] for s in ("vocals", "drums", "bass", "other")}
    stems_b = {s: decode_stereo(sep_b["paths"][s], target_sr=sr)[0] for s in ("vocals", "drums", "bass", "other")}

    b_gain = float(np.clip(match_loudness_gain(master_b, master_a), 0.88, 1.18))
    master_b = master_b * b_gain
    for s in stems_b:
        stems_b[s] = stems_b[s] * b_gain

    sA = max(1, int(plan_a["s"]))
    La = int(plan_a["land"])
    eA = int(plan_a["e"])
    Lb = int(plan_b["land"])
    eB = int(plan_b["e"])

    fam = str(tx.get("family") or "cut")
    ov_bars = int(tx.get("overlap") or 8) if fam == "blend" else min(8, max(4, Lb - int(tx.get("b_in") or max(1, Lb - 8))))
    ov_bars = max(4, min(16, ov_bars, eA - sA - 4, Lb - 1 if Lb > 4 else 4))

    a_pre_bar = max(1, sA - 4)
    a_bridge_start_bar = max(sA + 2, eA - ov_bars)
    b_bridge_start_bar = max(1, Lb - ov_bars)
    b_tail_end_bar = min(fb.n_bars, eB + 8)

    t_a_pre = fa.time_at(a_pre_bar) or 0.0
    t_a_in = fa.time_at(sA) or t_a_pre
    t_a_land = fa.time_at(La) or t_a_in
    t_a_br0 = fa.time_at(a_bridge_start_bar) or t_a_land
    t_a_br1 = fa.time_at(min(fa.n_bars, eA)) or (t_a_br0 + ov_bars * fa.bar_sec)

    t_b_br0 = fb.time_at(b_bridge_start_bar) or 0.0
    t_b_land = fb.time_at(Lb) or (t_b_br0 + ov_bars * fb.bar_sec)
    t_b_out_done = fb.time_at(min(fb.n_bars, eB)) or (t_b_land + 16 * fb.bar_sec)
    t_b_end = fb.time_at(b_tail_end_bar) or min(fb.length, t_b_out_done + 8 * fb.bar_sec)

    def _slice_2d(arr: np.ndarray, s0: float, s1: float) -> np.ndarray:
        idx0 = max(0, min(arr.shape[1], int(round(s0 * sr))))
        idx1 = max(idx0, min(arr.shape[1], int(round(s1 * sr))))
        return arr[:, idx0:idx1].copy()

    # Segment 1: Untouched Track A from `a_pre_bar` up to `a_bridge_start_bar`
    seg1_a = _slice_2d(master_a, t_a_pre, t_a_br0)

    # Segment 2: Stem-Choreographed Bridge (`ov_bars` at `fa.bpm`, transitioning cleanly into `fb.bpm` on B's drop)
    a_voc_ov = _slice_2d(stems_a["vocals"], t_a_br0, t_a_br1)
    a_oth_ov = _slice_2d(stems_a["other"], t_a_br0, t_a_br1)
    a_drm_ov = _slice_2d(stems_a["drums"] + stems_a["bass"], t_a_br0, t_a_br1)

    rate_b_to_a = (fa.bpm / fb.bpm) if fb.bpm > 0 else 1.0
    # Handle half/double time seamlessly (e.g. 75 <-> 150 BPM -> rate ~ 1.0!)
    if rate_b_to_a > 1.65:
        rate_b_to_a *= 0.5
    elif rate_b_to_a < 0.60:
        rate_b_to_a *= 2.0

    b_riser_raw = _slice_2d(stems_b["other"] + 0.85 * stems_b["drums"], t_b_br0, t_b_land)
    b_voc_raw = _slice_2d(stems_b["vocals"], t_b_br0, t_b_land)
    b_riser_sync = studio_stretch_stereo(b_riser_raw, sr=sr, rate=rate_b_to_a)
    b_voc_sync = studio_stretch_stereo(b_voc_raw, sr=sr, rate=rate_b_to_a)

    ov_n = max(1, a_voc_ov.shape[1])

    def _fit_n(x: np.ndarray, n: int) -> np.ndarray:
        if x.shape[1] >= n:
            return x[:, :n]
        return np.pad(x, ((0, 0), (0, n - x.shape[1])))

    a_voc_ov = _fit_n(a_voc_ov, ov_n)
    a_oth_ov = _fit_n(a_oth_ov, ov_n)
    a_drm_ov = _fit_n(a_drm_ov, ov_n)
    b_riser_sync = _fit_n(b_riser_sync, ov_n)
    b_voc_sync = _fit_n(b_voc_sync, ov_n)

    u = np.linspace(0.0, 1.0, ov_n, dtype=np.float32)
    # Track A drums+bass high-pass & fade out over first half of bridge; Track A vocal stays front-and-center!
    a_drm_swept = pedalboard_filter_sweep(a_drm_ov, sr, hp_start=25.0, hp_end=420.0) * np.clip(1.0 - 1.6 * u, 0.0, 1.0)[None, :]
    a_oth_swept = pedalboard_filter_sweep(a_oth_ov, sr, hp_start=120.0, hp_end=600.0) * np.clip(0.95 - 0.75 * u, 0.15, 1.0)[None, :]
    # Track A vocal rides cleanly until final bar (or wordplay pocket), then washes out into B's pre-drop callout!
    voc_hold_end = 0.78 if bridge_style == "wordplay_handoff" else 0.88
    a_voc_gain = np.where(u <= voc_hold_end, 1.0, np.clip((1.0 - u) / max(0.05, 1.0 - voc_hold_end), 0.0, 1.0)).astype(np.float32)
    b_voc_gain = np.where(u < voc_hold_end - 0.08, 0.0, np.clip((u - (voc_hold_end - 0.08)) / 0.15, 0.0, 1.0)).astype(np.float32)
    b_riser_swept = pedalboard_filter_sweep(b_riser_sync, sr, hp_start=320.0, hp_end=22.0) * np.linspace(0.30, 1.0, ov_n, dtype=np.float32)[None, :]

    seg2_bridge = a_drm_swept + a_oth_swept + (a_voc_ov * a_voc_gain[None, :]) + b_riser_swept + (b_voc_sync * b_voc_gain[None, :])

    # Lush 2-beat echo/reverb wash tail from Track A's vocal+synth floating over the first 2 bars of B's drop!
    tail_src = a_voc_ov[:, max(0, ov_n - int(2 * fa.beat_sec * sr)):] + 0.5 * a_oth_ov[:, max(0, ov_n - int(2 * fa.beat_sec * sr)):]
    wash_len = int(round(4.0 * fb.beat_sec * sr))
    tail_pad = np.pad(tail_src, ((0, 0), (0, wash_len)))
    wash_fx = apply_pedalboard_fx(tail_pad, sr, hp_hz=280.0, lp_hz=6800.0, reverb_wet=0.55,
                                  delay_sec=0.5 * fa.beat_sec, delay_mix=0.35)
    wash_tail = wash_fx[:, tail_src.shape[1]:tail_src.shape[1] + wash_len] * np.linspace(0.42, 0.0, wash_len, dtype=np.float32)[None, :]

    # Segment 3: 100% Untouched Track B Master Drop (`t_b_land` .. `t_b_end`) at Track B's native BPM!
    seg3_b = _slice_2d(master_b, t_b_land, t_b_end)
    m_wash = min(wash_tail.shape[1], seg3_b.shape[1])
    if m_wash > 0:
        seg3_b[:, :m_wash] += wash_tail[:, :m_wash]

    full_audio = np.concatenate([seg1_a, seg2_bridge, seg3_b], axis=1)
    full_audio = apply_pedalboard_fx(full_audio, sr=sr, limit_db=-0.4)
    written = write_audio_stereo(out_path, full_audio, sr=sr)

    # Exact cue timestamps in the new combined bridge track
    sec_in_start = round(max(0.0, t_a_in - t_a_pre), 3)
    sec_drop_1 = round(max(0.0, t_a_land - t_a_pre), 3)
    sec_drop_2 = round((seg1_a.shape[1] + seg2_bridge.shape[1]) / float(sr), 3)
    b_out_ov = int((plan_b.get("info") or {}).get("out", {}).get("overlap") or 8)
    b_fam_out = plan_b.get("family") or "cut"
    b_out_start_bar = (eB - b_out_ov) if b_fam_out == "blend" else max(Lb + 1, eB - 8)
    t_b_out_start = fb.time_at(min(fb.n_bars, max(1, b_out_start_bar))) or max(t_b_land, t_b_out_done - 8 * fb.bar_sec)

    sec_out_start = round(sec_drop_2 + max(0.0, t_b_out_start - t_b_land), 3)
    sec_out_done = round(sec_drop_2 + max(0.0, t_b_out_done - t_b_land), 3)
    loop_dur_sec = loop_bars * fb.bar_sec
    sec_loop_start = round(max(sec_drop_2 + fb.bar_sec, sec_out_start - loop_dur_sec), 3)
    sec_loop_end = round(sec_out_start, 3)

    # Multi-segment `<TEMPO>` grid: Track A BPM from start to `sec_drop_2`, then Track B BPM from `sec_drop_2`!
    first_beat_a = round(max(0.0, (float(fa.times[0]) - t_a_pre) % fa.beat_sec), 3) if len(fa.times) else 0.0
    tempos = [{"sec": first_beat_a, "bpm": round(float(fa.bpm), 2)}]
    if abs(fb.bpm - fa.bpm) >= 0.15:
        tempos.append({"sec": sec_drop_2, "bpm": round(float(fb.bpm), 2)})

    sa = (fa.title or fa.id)[:18].strip()
    sb = (fb.title or fb.id)[:18].strip()
    cues = [
        {"sec": sec_in_start, "end_sec": None, "color": "green", "slot": "A", "type": "both",
         "comment": f"MIX IN: {sa} (Bridge Edit)"},
        {"sec": sec_drop_1, "end_sec": None, "color": "magenta", "slot": "B", "type": "both",
         "comment": f"DROP 1: {sa}"},
        {"sec": sec_drop_2, "end_sec": None, "color": "purple", "slot": "E", "type": "both",
         "comment": f"BRIDGE DROP 2: {sb} (hands-free!)"},
        {"sec": sec_out_start, "end_sec": None, "color": "red", "slot": "C", "type": "both",
         "comment": f"MIX OUT: {sb}"},
        {"sec": sec_out_done, "end_sec": None, "color": "red", "slot": None, "type": "memory",
         "comment": f"OUT DONE: leave {sb}"},
    ]
    if sec_loop_end > sec_loop_start + 0.5:
        cues.append({
            "sec": sec_loop_start, "end_sec": sec_loop_end, "color": "orange", "slot": "D", "type": "hot_loop",
            "comment": f"SAFETY LOOP {loop_bars} bars (Pad D)",
        })

    return {
        "path": str(written),
        "kind": "option_b_bridge",
        "bridge_style": bridge_style,
        "a_id": fa.id,
        "b_id": fb.id,
        "title": f"{fa.title} x {fb.title} [Setbox Bridge]",
        "artist": f"{fa.artist} x {fb.artist}".strip(" x"),
        "bpm": round(float(fb.bpm), 2),
        "key": fb.key or fa.key,
        "duration_sec": round(full_audio.shape[1] / float(sr), 2),
        "tempos": tempos,
        "cues": cues,
    }


def build_plan_stem_edits(engine: Any, plan_id: int, mode: str = "option_c",
                          stem_quality: str = "pro", out_dir: Optional[str | Path] = None) -> dict[str, Any]:
    """Evaluate a saved plan under Option C, render needed Option A / Option B `.flac` files to
    `D:/dj-setbox/edits/plan-<id>/`, and write a ready-to-import `rekordbox_edits.xml` playlist."""
    from . import profiles as _profiles
    from .audio import find_wordplay_pairs

    plan = engine.store.plan(int(plan_id))
    prof = _profiles.load(plan.get("profile") or "festival_edm")
    loop_bars = int((prof.get("deck_aids") or {}).get("safety_loop_bars") or 4)
    tracks = plan["tracks"]
    fs_list = engine.features_many([t["track_id"] for t in tracks])
    fs_map = {f.id: f for f in fs_list}
    wp_pairs = find_wordplay_pairs(fs_list)
    # Also honour user-pinned wordplay pairs from store
    for (pa, pb), meta in engine.store.pair_pins().items():
        if "wordplay" in str(meta.get("note") or "").lower():
            wp_pairs.setdefault((pa, pb), ["pinned_wordplay"])

    dest_dir = Path(out_dir) if out_dir else (paths.edits_dir() / f"plan-{plan_id}")
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Build transition map by 1-based position `a`
    tx_by_pos: dict[int, dict[str, Any]] = {}
    for t in tracks[:-1]:
        out_info = (t.get("info") or {}).get("out") or {}
        if out_info:
            tx_by_pos[int(t["pos"])] = out_info

    by_track_cues: dict[str, list[dict]] = {}
    for q in plan.get("cues") or []:
        by_track_cues.setdefault(str(q["track_id"]), []).append(q)

    stem_prefs = engine.store.stem_intro_prefs()
    board_pads_added = 0
    playlist_items: list[ExportTrack] = []
    rendered_edits: list[dict[str, Any]] = []
    idx = 0
    n_tracks = len(tracks)

    while idx < n_tracks:
        t_cur = tracks[idx]
        pos = int(t_cur["pos"])
        fa = fs_map[str(t_cur["track_id"])]

        if idx < n_tracks - 1 and pos in tx_by_pos:
            t_nxt = tracks[idx + 1]
            fb = fs_map[str(t_nxt["track_id"])]
            tx = tx_by_pos[pos]
            decision = classify_transition_edit(fa, fb, tx, prof, wordplay_pairs=wp_pairs,
                                                mode=mode, stem_prefs=stem_prefs)

            if decision["action"] == "board_word_loop":
                hook_w = str(decision.get("loop_word") or "hook")
                a_exit_sec = fa.time_at(int(tx.get("a_end") or t_cur["e"] or fa.n_bars))
                b_in_sec = fb.time_at(int(tx.get("b_in") or t_nxt["s"] or 1))
                wloop = detect_board_word_loop(
                    fa, fb, loop_word=hook_w, target_exit_sec=a_exit_sec,
                    b_beat1_sec=b_in_sec, stem_quality=stem_quality,
                )
                engine.store.set_custom_pad(
                    fa.id, "E", wloop["loop_start_sec"], wloop["loop_end_sec"],
                    color="cyan", comment=f"WORD LOOP: '{hook_w}' -> {(fb.title or fb.id)[:14]}",
                    role="word_loop",
                )
                if wloop["b_pickup_ms"] > 8.0:
                    engine.store.set_custom_pad(
                        fb.id, "A", wloop["b_cue_sec"], None,
                        color="green", comment=f"MIX IN ('{hook_w}' pickup -{int(round(wloop['b_pickup_ms']))}ms)",
                        role="pad_a",
                    )
                board_pads_added += 1

            elif decision["action"] == "bridge_mashup":
                shared_hooks = [w for w in wp_pairs.get((fa.id, fb.id), []) if w and w != "pinned_wordplay"]
                if decision.get("bridge_style") == "wordplay_handoff" and shared_hooks:
                    hook_w = shared_hooks[0]
                    fn = f"{pos:02d}_{_slug(fa.title)}_x_{_slug(fb.title)}_5x_{_slug(hook_w)}_Bridge.flac"
                    br = render_wordplay_stutter_bridge(
                        fa, fb, out_path=dest_dir / fn, loop_word=hook_w, loop_count=5,
                        a_in_sec=fa.time_at(int(t_cur["s"])),
                        a_out_done_sec=fa.time_at(int(tx["a_end"])),
                        b_beat1_sec=fb.time_at(int(tx["b_in"])),
                        b_drop_sec=fb.time_at(int(tx.get("b_land") or t_nxt["land"])),
                        b_out_start_sec=fb.time_at(int(t_nxt["e"]) - 4),
                        b_out_done_sec=fb.time_at(int(t_nxt["e"])),
                        loop_bars=loop_bars, stem_quality=stem_quality, lib=engine.lib,
                    )
                else:
                    fn = f"{pos:02d}_{_slug(fa.title)}_x_{_slug(fb.title)}_Setbox_Bridge.flac"
                    br = render_option_b_bridge(
                        fa, fb, t_cur, t_nxt, tx, dest_dir / fn,
                        bridge_style=decision.get("bridge_style", "vocal_over_riser_dropswap"),
                        loop_bars=loop_bars, stem_quality=stem_quality,
                    )
                br["pos_merged"] = [pos, pos + 1]
                br["reason"] = decision["reason"]
                rendered_edits.append(br)
                exp_cues = [
                    ExportCue(
                        sec=c["sec"], color=c["color"], comment=c["comment"],
                        slot=c.get("slot"), end_sec=c.get("end_sec"), kind=c.get("type", "memory"),
                    )
                    for c in br["cues"]
                ]
                playlist_items.append(ExportTrack(
                    id=f"bridge_{fa.id}_{fb.id}",
                    title=br["title"], artist=br["artist"], bpm=br["bpm"], key=br["key"],
                    length_sec=br["duration_sec"], location=br["path"],
                    first_beat_sec=br["tempos"][0]["sec"], cues=exp_cues, tempos=br["tempos"],
                ))
                idx += 2  # Consumed both Track A and Track B into one hands-free bridge item!
                continue

        # Check if THIS track (`t_cur`) was flagged as Option A (`clean_intro`) by the PREVIOUS transition!
        prev_pos = pos - 1
        opt_a_meta = None
        if prev_pos >= 1 and prev_pos in tx_by_pos:
            f_prev = fs_map[str(tracks[idx - 1]["track_id"])]
            dec_prev = classify_transition_edit(f_prev, fa, tx_by_pos[prev_pos], prof,
                                                wordplay_pairs=wp_pairs, mode=mode, stem_prefs=stem_prefs)
            if dec_prev["action"] == "clean_intro":
                fn_a = f"{pos:02d}_{_slug(fa.title)}_Stem_Clean_Intro.flac"
                opt_a_meta = render_option_a_clean_intro(
                    fa, b_in_bar=int(t_cur["s"]), b_land_bar=int(t_cur["land"]),
                    out_path=dest_dir / fn_a,
                    strip_stems=tuple(dec_prev.get("strip_stems") or ("drums", "bass")),
                    stem_quality=stem_quality,
                )
                opt_a_meta["pos"] = pos
                opt_a_meta["reason"] = dec_prev["reason"]
                rendered_edits.append(opt_a_meta)

        loc = opt_a_meta["path"] if opt_a_meta else (engine.lib.content(fa.id).FolderPath or "")
        title_str = f"{fa.title} [Stem-Clean Intro]" if opt_a_meta else (t_cur["info"].get("title") or fa.title)
        cpads_track = engine.store.custom_pads([fa.id]).get(fa.id, [])
        exp_cues_single = _standard_export_cues(fa, t_cur, by_track_cues.get(fa.id, []),
                                                loop_bars=loop_bars, custom_pads=cpads_track)
        playlist_items.append(ExportTrack(
            id=f"clean_{fa.id}" if opt_a_meta else fa.id,
            title=title_str, artist=t_cur["info"].get("artist") or fa.artist,
            bpm=fa.bpm, key=fa.key, length_sec=fa.length, location=loc,
            first_beat_sec=float(fa.times[0]) if len(fa.times) else 0.0,
            cues=exp_cues_single,
        ))
        idx += 1

    label_mode = "Board-First" if mode == "board_first" else "Setbox Option C"
    set_name = f"{plan.get('name') or f'Plan {plan_id}'} [{label_mode}]"
    exp_set = ExportSet(name=set_name, tracks=playlist_items)
    _, xml_bytes = EXPORTERS["rekordbox_xml"](exp_set)
    xml_path = dest_dir / "rekordbox_edits.xml"
    xml_path.write_bytes(xml_bytes)

    manifest = {
        "plan_id": int(plan_id),
        "mode": mode,
        "edits_dir": str(dest_dir),
        "rekordbox_xml": str(xml_path),
        "original_track_count": n_tracks,
        "final_playlist_count": len(playlist_items),
        "board_word_loop_pads": board_pads_added,
        "option_a_clean_intros": sum(1 for e in rendered_edits if e["kind"] == "option_a_clean_intro"),
        "option_b_bridges": sum(1 for e in rendered_edits if e["kind"] in ("option_b_bridge", "wordplay_stutter_bridge")),
        "edits": rendered_edits,
        "warnings": exp_set.warnings,
    }
    (dest_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _snap_zero_crossing(mono: np.ndarray, idx: int, radius: int = 180) -> int:
    """Snap sample index `idx` to the quietest zero-crossing within `+-radius` samples (~4ms at 44.1 kHz)."""
    n = len(mono)
    if n < 4:
        return max(0, min(n, idx))
    lo = max(1, idx - radius)
    hi = min(n - 1, idx + radius)
    if hi <= lo:
        return max(0, min(n - 1, idx))
    seg = mono[lo - 1:hi + 1]
    zc = np.where(seg[:-1] * seg[1:] <= 0)[0]
    if len(zc):
        cands = lo + zc
        return int(cands[int(np.argmin(np.abs(cands - idx)))])
    return int(lo + int(np.argmin(np.abs(mono[lo:hi]))))


def _crossfade_concat(parts: list[np.ndarray], xf: int) -> np.ndarray:
    """Join stereo chunks `(2, N)` with `xf`-sample linear crossfades."""
    valid = [p for p in parts if p.shape[1] > 0]
    if not valid:
        return np.zeros((2, 0), dtype=np.float32)
    out = valid[0]
    for nxt in valid[1:]:
        k = min(xf, out.shape[1] // 2, nxt.shape[1] // 2)
        if k > 4:
            w_out = np.linspace(1.0, 0.0, k, dtype=np.float32)[None, :]
            w_in = np.linspace(0.0, 1.0, k, dtype=np.float32)[None, :]
            mid = out[:, -k:] * w_out + nxt[:, :k] * w_in
            out = np.concatenate([out[:, :-k], mid, nxt[:, k:]], axis=1)
        else:
            out = np.concatenate([out, nxt], axis=1)
    return out


def _sculpt_word_grain(voc_grain: np.ndarray, sr: int, target_dur_sec: float) -> np.ndarray:
    """Fit a sung vocal word grain (`(2, N)`) cleanly into `target_dur_sec` while preserving BOTH its
    natural opening consonant (`first 125ms`, e.g. 'g-ir') AND its natural ending consonant/sibilant
    (`last 130ms`, e.g. 'ls') untouched at 1.0x — time-compressing only the sustained middle vowel!"""
    n_in = voc_grain.shape[1]
    target_n = max(256, int(round(target_dur_sec * sr)))
    if n_in == 0:
        return np.zeros((2, target_n), dtype=np.float32)

    attack_n = min(n_in // 3, int(round(0.125 * sr)))
    coda_n = min(n_in // 3, int(round(0.130 * sr)))
    xf = int(round(0.012 * sr))
    mid_in_n = n_in - attack_n - coda_n
    mid_target_n = target_n - attack_n - coda_n + 2 * xf

    if n_in > int(target_n * 1.03) and mid_in_n > 1000 and mid_target_n > 500:
        head = voc_grain[:, :attack_n]
        mid_raw = voc_grain[:, attack_n:n_in - coda_n]
        coda = voc_grain[:, n_in - coda_n:]
        rate = max(0.75, min(2.8, mid_raw.shape[1] / float(mid_target_n)))
        mid_fit = studio_stretch_stereo(mid_raw, sr=sr, rate=rate)
        grain = _crossfade_concat([head, mid_fit, coda], xf=xf)
    elif n_in > int(target_n * 1.03) and n_in - attack_n > 1024 and target_n - attack_n > 512:
        head = voc_grain[:, :attack_n]
        tail_raw = voc_grain[:, attack_n:]
        rate = max(0.75, min(2.4, tail_raw.shape[1] / float(max(256, target_n - attack_n + xf))))
        tail_fit = studio_stretch_stereo(tail_raw, sr=sr, rate=rate)
        grain = _crossfade_concat([head, tail_fit], xf=xf)
    else:
        grain = voc_grain.copy()

    if grain.shape[1] > target_n:
        grain = grain[:, :target_n].copy()
    elif grain.shape[1] < target_n:
        grain = np.pad(grain, ((0, 0), (0, target_n - grain.shape[1])))

    fade_in = min(grain.shape[1] // 4, int(round(0.005 * sr)))
    fade_out = min(grain.shape[1] // 4, int(round(0.022 * sr)))
    if fade_in > 2:
        grain[:, :fade_in] *= np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, fade_in, dtype=np.float32))[None, :]
    if fade_out > 2:
        grain[:, -fade_out:] *= np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, fade_out, dtype=np.float32))[None, :]
    return grain.astype(np.float32)


def _locate_word_near_exit(vocal_path: Path, loop_word: str, target_exit_sec: float,
                           search_back_sec: float = 12.0,
                           cached_words: Optional[list[dict[str, Any]]] = None) -> tuple[float, float]:
    """Find `(start_sec, end_sec)` of the clearest, best-articulated occurrence of `loop_word` near `target_exit_sec`.

    Scores candidates not just by proximity to `target_exit_sec`, but by true acoustic articulation:
    * Consonant closure contrast (`peak_rms / pre_valley_rms`) so slurred vowel glides (e.g. `'Broad-way-yirls'`)
      never beat a crisp consonant attack (`'Broad-way GIRLS'`).
    * High-frequency (`5.5-12 kHz`) sibilant burst verification & offset snapping when `loop_word` ends in
      `s/z/x/sh/ch`, cutting cleanly right as the `'s'` finishes before any following word (`'alone'`) starts.
    """
    from scipy.signal import butter, sosfilt
    from .audio import _norm_hook_token, transcribe_lyrics_whisper

    w_low = loop_word.strip().lower()
    w_norm = _norm_hook_token(w_low)
    wants_end_sib = w_low.endswith(("s", "z", "x", "sh", "ch", "ce", "se"))
    s0 = max(0.0, target_exit_sec - search_back_sec)
    dur = search_back_sec + 3.5

    raw_words: list[dict[str, Any]] = []
    if cached_words:
        raw_words.extend(w for w in cached_words if s0 - 0.5 <= float(w.get("start", -1.0)) <= target_exit_sec + 2.5)
    tr = transcribe_lyrics_whisper(vocal_path, start_sec=s0, duration_sec=dur, model_size="small", vad_filter=False)
    if tr and tr.get("words"):
        raw_words.extend(tr["words"])

    voc_slice, sr = decode_stereo(vocal_path, target_sr=44100, start_sec=s0, duration_sec=dur + 0.5)
    mono_slice = voc_slice.mean(axis=0)
    sos_hf = butter(4, [5500.0, 12000.0], btype="bandpass", fs=sr, output="sos")
    hf_slice = sosfilt(sos_hf, mono_slice) if len(mono_slice) > 64 else mono_slice

    def _refine_and_score(ws: float, we: float, prob: float, exact_tok: bool, prev_end: float) -> tuple[float, float, float]:
        prev_bound = max(s0, prev_end - 0.04) if prev_end > 0.0 else s0
        win_t0 = max(prev_bound, ws - 0.22)
        win_t1 = min(s0 + len(mono_slice) / sr, max(ws + 0.55, we + 0.28))
        i0 = max(0, int(round((win_t0 - s0) * sr)))
        i1 = min(len(mono_slice), int(round((win_t1 - s0) * sr)))
        seg = mono_slice[i0:i1]
        seg_hf = hf_slice[i0:i1]
        hop = int(0.01 * sr)
        if len(seg) < hop * 8:
            return round(ws, 3), round(max(ws + 0.38, we), 3), -5.0

        rms = np.array([float(np.sqrt(np.mean(seg[k:k + hop] ** 2))) for k in range(0, len(seg) - hop, hop)])
        sib = np.array([float(np.sqrt(np.mean(seg_hf[k:k + hop] ** 2))) for k in range(0, len(seg_hf) - hop, hop)])
        pre_n = min(len(rms) - 4, max(4, int(round((ws - win_t0 + 0.06) / 0.01))))
        valley_i = int(np.argmin(rms[:pre_n]))
        ref_s = win_t0 + valley_i * 0.01
        valley_rms = float(rms[valley_i])
        body_end_est = min(len(rms), valley_i + 55)
        peak_rms = float(rms[valley_i:body_end_est].max()) if body_end_est > valley_i else float(rms.max())
        peak_rms = max(peak_rms, 1e-4)

        # Locate exact word offset: if word ends in sibilant ('s'/'z'), snap right after the HF sibilant burst!
        end_i = min(len(rms) - 1, valley_i + 48)
        sib_bonus = 0.0
        if wants_end_sib and valley_i + 20 < len(sib):
            tail_lo = valley_i + 20
            tail_hi = min(len(sib), valley_i + 68)
            sib_win = sib[tail_lo:tail_hi]
            if len(sib_win):
                sib_pk_rel = int(np.argmax(sib_win))
                sib_pk_val = float(sib_win[sib_pk_rel])
                sib_pk_i = tail_lo + sib_pk_rel
                sib_ratio = sib_pk_val / max(float(rms[sib_pk_i]), 1e-4)
                if sib_pk_val >= 0.012 and sib_ratio >= 0.25:
                    sib_bonus = min(2.6, 1.4 + 2.0 * sib_ratio)
                    # Cut cleanly right as sibilant decays OR before next word's vowel rises!
                    end_i = min(len(rms) - 1, sib_pk_i + 2)
                    for k in range(sib_pk_i + 1, min(len(rms), sib_pk_i + 6)):
                        if sib[k] < 0.50 * sib_pk_val or rms[k] > 1.20 * rms[sib_pk_i]:
                            end_i = k
                            break
                else:
                    sib_bonus = -1.8  # Missing expected trailing 's'/'z'!
        else:
            min_wf = max(valley_i + 26, int((we - win_t0) / 0.01))
            for k in range(min(len(rms) - 1, min_wf), len(rms)):
                if rms[k] < 0.24 * peak_rms:
                    end_i = k
                    break

        ref_e = max(ref_s + 0.34, min(ref_s + 0.88, win_t0 + end_i * 0.01))
        plosive_contrast = min(6.0, peak_rms / max(valley_rms, 0.018))
        # Mild recency preference (0.12/s) so a razor-crisp word 3-4s earlier ALWAYS beats a slurred syllable!
        prox_score = -0.12 * abs(target_exit_sec - ref_e)
        before_bonus = 0.8 if ref_s <= target_exit_sec + 0.15 else -1.5
        dur_natural = -1.2 * max(0.0, (ref_e - ref_s) - 0.65)
        total_score = (
            0.45 * plosive_contrast
            + sib_bonus
            + prox_score
            + before_bonus
            + dur_natural
            + 0.3 * prob
            + (0.45 if exact_tok else 0.0)
            + (1.2 if peak_rms >= 0.09 else -0.8)
        )
        return round(ref_s, 3), round(ref_e, 3), total_score

    scored: list[tuple[float, float, float]] = []
    sorted_words = sorted(raw_words, key=lambda x: float(x.get("start", 0.0)))
    for idx_w, w in enumerate(sorted_words):
        tok = re.sub(r"[^a-z']", "", str(w.get("word") or "").lower())
        if tok and (_norm_hook_token(tok) == w_norm or w_norm in tok):
            ws, we = float(w["start"]), float(w["end"])
            if s0 - 0.3 <= ws <= target_exit_sec + 2.8:
                prev_end = 0.0
                for pw in reversed(sorted_words[:idx_w]):
                    pe = float(pw.get("end", 0.0))
                    if pe <= ws + 0.06:
                        prev_end = max(prev_end, pe)
                        break
                rs, re_t, sc = _refine_and_score(ws, we, float(w.get("prob", 0.6)), tok == w_low, prev_end)
                scored.append((sc, rs, re_t))

    if scored:
        best_sc, best_s, best_e = max(scored, key=lambda x: x[0])
        return best_s, best_e

    return round(max(0.0, target_exit_sec - 1.1), 3), round(target_exit_sec - 0.25, 3)


def _find_vocal_pickup_lead_sec(vocal_path: Path, beat1_sec: float, max_lookback: float = 0.14) -> float:
    """Return how many seconds BEFORE `beat1_sec` Track B's opening consonant ('G' in 'GIRLS') begins."""
    s0 = max(0.0, beat1_sec - max_lookback)
    if beat1_sec <= 0.02:
        return 0.0
    voc, sr = decode_stereo(vocal_path, target_sr=44100, start_sec=s0, duration_sec=(beat1_sec - s0) + 0.12)
    mono = np.abs(voc.mean(axis=0))
    pk = float(mono.max()) or 1.0
    above = np.where(mono >= 0.12 * pk)[0]
    if len(above):
        onset_sec = s0 + float(above[0]) / float(sr) - 0.008  # 8ms breath safety
        return max(0.0, min(max_lookback, beat1_sec - max(0.0, onset_sec)))
    return 0.0


def render_wordplay_stutter_bridge(
    fa: TrackFeatures,
    fb: TrackFeatures,
    out_path: str | Path,
    loop_word: str = "girls",
    loop_count: int = 5,
    beat_subdiv: float = 1.0,
    a_in_sec: Optional[float] = None,
    a_out_done_sec: Optional[float] = None,
    a_word_span_sec: Optional[tuple[float, float]] = None,
    b_beat1_sec: Optional[float] = None,
    b_drop_sec: Optional[float] = None,
    b_out_start_sec: Optional[float] = None,
    b_out_done_sec: Optional[float] = None,
    preroll_bars_a: int = 4,
    loop_bars: int = 4,
    stem_quality: str = "pro",
    lib: Any = None,
    sr: int = STUDIO_SR,
) -> dict[str, Any]:
    """Render a surgical DJ Word-Loop Bridge: plays Track A into `loop_word`, catches & beat-loops
    Track A's isolated vocal singing `loop_word` `loop_count` times (`'girls girls girls girls girls'`)
    locked onto Track B's beat grid, and lands Hit `(loop_count + 1)` dead-on Track B's opening hook!"""
    master_a, sr = decode_stereo(Path(fa.folder_path), target_sr=sr)
    master_b, sr = decode_stereo(Path(fb.folder_path), target_sr=sr)
    sep_a = separate_track_stems(fa.id, Path(fa.folder_path), quality=stem_quality, sr=sr)
    sep_b = separate_track_stems(fb.id, Path(fb.folder_path), quality=stem_quality, sr=sr)
    voc_a_full, _ = decode_stereo(sep_a["paths"]["vocals"], target_sr=sr)
    inst_a_full = (decode_stereo(sep_a["paths"]["other"], target_sr=sr)[0]
                   + decode_stereo(sep_a["paths"]["drums"], target_sr=sr)[0]
                   + decode_stereo(sep_a["paths"]["bass"], target_sr=sr)[0])

    b_gain = float(np.clip(match_loudness_gain(master_b, master_a), 0.88, 1.18))
    master_b = master_b * b_gain

    # Auto-discover user cues from Rekordbox `master.db` if `lib` is provided
    if lib is not None:
        try:
            ca_cues = [q for q in lib.cues(lib.content(fa.id)) if q["type"] == "memory"]
            cb_cues = [q for q in lib.cues(lib.content(fb.id)) if q["type"] == "memory"]
            for q in ca_cues:
                cm = (q.get("comment") or "").upper()
                if a_in_sec is None and (cm.startswith("IN:") or cm.startswith("IN START:")):
                    a_in_sec = float(q["position_sec"])
                if a_out_done_sec is None and cm.startswith("OUT DONE:"):
                    a_out_done_sec = float(q["position_sec"])
            for q in cb_cues:
                cm = (q.get("comment") or "").upper()
                if b_beat1_sec is None and (cm.startswith("IN:") or cm.startswith("IN START:")):
                    b_beat1_sec = float(q["position_sec"])
                if b_drop_sec is None and cm.startswith("IN DONE:"):
                    b_drop_sec = float(q["position_sec"])
                if b_out_start_sec is None and cm.startswith("OUT START:"):
                    b_out_start_sec = float(q["position_sec"])
                if b_out_done_sec is None and cm.startswith("OUT DONE:"):
                    b_out_done_sec = float(q["position_sec"])
        except Exception:
            pass

    a_in_sec = a_in_sec if a_in_sec is not None else (fa.time_at(max(1, fa.n_bars - 24)) or 0.0)
    a_out_done_sec = a_out_done_sec if a_out_done_sec is not None else min(fa.length, a_in_sec + 32.0)
    b_beat1_sec = b_beat1_sec if b_beat1_sec is not None else (float(fb.times[0]) if len(fb.times) else 0.0)
    b_drop_sec = b_drop_sec if b_drop_sec is not None else (fb.time_at(min(fb.n_bars, 25)) or (b_beat1_sec + 30.0))
    b_out_start_sec = b_out_start_sec if b_out_start_sec is not None else max(b_drop_sec + 4 * fb.bar_sec, fb.length - 24.0)
    b_out_done_sec = b_out_done_sec if b_out_done_sec is not None else min(fb.length, b_out_start_sec + 8 * fb.bar_sec)

    voc_a_path = Path(sep_a["paths"]["vocals"])
    voc_b_path = Path(sep_b["paths"]["vocals"])
    if a_word_span_sec is not None:
        w_t0, w_t1 = float(a_word_span_sec[0]), float(a_word_span_sec[1])
    else:
        cached_w = (fa.deep or {}).get("lyric_words") if getattr(fa, "deep", None) else None
        w_t0, w_t1 = _locate_word_near_exit(voc_a_path, loop_word, a_out_done_sec, cached_words=cached_w)

    # Snap Track A cut-into-loop point to clean zero-crossing right at `w_t0`
    t_a_start = max(0.0, a_in_sec - preroll_bars_a * fa.bar_sec)
    i_a_start = max(0, int(round(t_a_start * sr)))
    i_w0 = _snap_zero_crossing(voc_a_full.mean(0), int(round(w_t0 * sr)))
    i_w1 = _snap_zero_crossing(voc_a_full.mean(0), min(voc_a_full.shape[1] - 1, int(round(w_t1 * sr))))

    # Segment 1: Untouched Track A up to the exact `'g'` onset of `loop_word` (`i_w0`)
    seg1_a = master_a[:, i_a_start:i_w0].copy()

    # Segment 2: `loop_count` beat-locked repeats of Track A's isolated `loop_word` vocal!
    b_beat_sec = (60.0 / float(fb.bpm)) * float(beat_subdiv)
    step_samples = max(256, int(round(b_beat_sec * sr)))
    total_loop_samples = loop_count * step_samples
    seg2_loop = np.zeros((2, total_loop_samples + int(0.35 * sr)), dtype=np.float32)

    raw_word_voc = voc_a_full[:, i_w0:i_w1].copy()
    voc_grain_base = _sculpt_word_grain(raw_word_voc, sr=sr, target_dur_sec=b_beat_sec * 0.94)

    # Match Hit #1 seamlessly to Track A's immediately preceding vocal phrase and ramp smoothly into Track B's opening hook!
    pre_voc_slice = voc_a_full[:, max(0, i_w0 - int(0.45 * sr)):i_w0]
    a_prev_rms = float(np.sqrt(np.mean(pre_voc_slice ** 2))) if pre_voc_slice.shape[1] > 256 else 0.11
    b_hook_slice = master_b[:, int(b_beat1_sec * sr):min(master_b.shape[1], int((b_beat1_sec + 0.35) * sr))]
    b_hook_rms = float(np.sqrt(np.mean(b_hook_slice ** 2))) if b_hook_slice.shape[1] > 256 else 0.15
    grain_rms = float(np.sqrt(np.mean(voc_grain_base[:, :max(256, int(voc_grain_base.shape[1] * 0.85))] ** 2))) or 0.08

    start_target_rms = max(0.075, min(0.118, a_prev_rms * 0.95))
    end_target_rms = max(start_target_rms * 1.05, min(0.138, b_hook_rms * 0.85))

    # Smoothly decay Track A's underlying guitar/instrumental bed across Hits 1..2 so there's zero abrupt drop-out!
    inst_tail_len = min(inst_a_full.shape[1] - i_w0, int(round(2.0 * b_beat_sec * sr)))
    if inst_tail_len > 256:
        inst_bed = inst_a_full[:, i_w0:i_w0 + inst_tail_len].copy()
        inst_bed = apply_pedalboard_fx(inst_bed, sr, lp_hz=2800.0, reverb_wet=0.28)
        inst_fade = np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, inst_tail_len, dtype=np.float32))[None, :]
        seg2_loop[:, :inst_tail_len] += inst_bed * inst_fade

    # Stamp all `loop_count` vocal hits (`girls [1] - girls [2] - girls [3] - girls [4] - girls [5]`)
    for k in range(loop_count):
        pos = k * step_samples
        prog = k / max(1, loop_count - 1)
        desired_rms = start_target_rms + (end_target_rms - start_target_rms) * prog
        hit = voc_grain_base.copy()
        if k >= 2:
            # Subtle airy stereo shimmer on later repeats, RMS-compensated so loudness never jumps artificially!
            fx_hit = apply_pedalboard_fx(hit, sr, hp_hz=90.0 + 40.0 * prog, reverb_wet=0.04 + 0.08 * prog)
            fx_rms = float(np.sqrt(np.mean(fx_hit[:, :max(256, int(fx_hit.shape[1] * 0.85))] ** 2))) or grain_rms
            hit = fx_hit * (grain_rms / fx_rms)
        hit = hit * float(np.clip(desired_rms / grain_rms, 0.65, 1.85))
        if pos > 0:
            duck_n = min(pos, int(0.015 * sr))
            seg2_loop[:, pos - duck_n:pos] *= np.linspace(1.0, 0.20, duck_n, dtype=np.float32)[None, :]
        end_p = min(seg2_loop.shape[1], pos + hit.shape[1])
        seg2_loop[:, pos:end_p] += hit[:, :end_p - pos]

    # Subtle airy tension riser swelling underneath Hits 3..loop_count and cutting cleanly on Track B Beat 1!
    riser_start = step_samples
    riser_len = max(0, total_loop_samples - riser_start)
    if riser_len > 1024:
        rng = np.random.default_rng(777)
        nz = rng.normal(0.0, 0.009, (2, riser_len)).astype(np.float32)
        nz_swept = pedalboard_filter_sweep(nz, sr, hp_start=600.0, hp_end=2800.0, lp_start=2200.0, lp_end=10500.0)
        swell = (np.linspace(0.0, 1.0, riser_len, dtype=np.float32) ** 2.2)[None, :]
        seg2_loop[:, riser_start:total_loop_samples] += nz_swept * swell

    # Trim any vocal reverb overhang past `total_loop_samples` with a crisp 35ms fade so Track B's 'GIRLS' owns Beat 1!
    overhang = min(seg2_loop.shape[1] - total_loop_samples, int(0.045 * sr))
    if overhang > 4:
        seg2_loop[:, total_loop_samples:total_loop_samples + overhang] *= np.linspace(0.35, 0.0, overhang, dtype=np.float32)[None, :]

    # Segment 3: Track B starting seamlessly on Beat `loop_count + 1` (`total_loop_samples`),
    # tucked backward by `pickup_lead_sec` so Track B's pre-beat 'G' consonant lands intact!
    pickup_lead_sec = _find_vocal_pickup_lead_sec(voc_b_path, b_beat1_sec)
    t_b_slice_start = max(0.0, b_beat1_sec - pickup_lead_sec)
    lead_samples = int(round((b_beat1_sec - t_b_slice_start) * sr))
    t_b_end = min(fb.length, b_out_done_sec + 4.0 * fb.bar_sec)
    i_b0 = max(0, int(round(t_b_slice_start * sr)))
    i_b1 = min(master_b.shape[1], int(round(t_b_end * sr)))
    seg3_b = master_b[:, i_b0:i_b1].copy()
    if lead_samples > 16 and seg3_b.shape[1] > 32:
        f_b_in = min(lead_samples // 2, int(0.008 * sr))
        if f_b_in > 2:
            seg3_b[:, :f_b_in] *= np.linspace(0.0, 1.0, f_b_in, dtype=np.float32)[None, :]

    # Stitch Segment 1 + Segment 2 + Segment 3 with exact sample-accurate Beat-1 alignment!
    b_beat1_global_sample = seg1_a.shape[1] + total_loop_samples
    b_insert_sample = max(0, b_beat1_global_sample - lead_samples)
    total_n = max(seg1_a.shape[1] + total_loop_samples + overhang, b_insert_sample + seg3_b.shape[1])
    full_audio = np.zeros((2, total_n), dtype=np.float32)
    full_audio[:, :seg1_a.shape[1]] += seg1_a
    full_audio[:, seg1_a.shape[1]:seg1_a.shape[1] + total_loop_samples + overhang] += seg2_loop[:, :total_loop_samples + overhang]
    full_audio[:, b_insert_sample:b_insert_sample + seg3_b.shape[1]] += seg3_b

    full_audio = apply_pedalboard_fx(full_audio, sr=sr, limit_db=-0.4)
    written = write_audio_stereo(Path(out_path), full_audio, sr=sr)

    # Compute exact cue & multi-tempo timestamps in the rendered `.flac`
    sec_mix_in = round((a_in_sec - t_a_start), 3)
    sec_loop_trigger = round(seg1_a.shape[1] / float(sr), 3)
    sec_b_hook = round(b_beat1_global_sample / float(sr), 3)
    sec_b_drop = round(sec_b_hook + max(0.0, b_drop_sec - b_beat1_sec), 3)
    sec_out_start = round(sec_b_hook + max(0.0, b_out_start_sec - b_beat1_sec), 3)
    sec_out_done = round(sec_b_hook + max(0.0, b_out_done_sec - b_beat1_sec), 3)
    safety_dur = loop_bars * fb.bar_sec
    sec_safety_0 = round(max(sec_b_drop + fb.bar_sec, sec_out_start - safety_dur), 3)

    first_beat_a = round(max(0.0, (float(fa.times[0]) - t_a_start) % fa.beat_sec), 3) if len(fa.times) else 0.0
    tempos = [
        {"sec": first_beat_a, "bpm": round(float(fa.bpm), 2)},
        {"sec": sec_loop_trigger, "bpm": round(float(fb.bpm), 2)},
    ]
    sa = (fa.title or fa.id)[:18].strip()
    sb = (fb.title or fb.id)[:18].strip()
    cues = [
        {"sec": sec_mix_in, "end_sec": None, "color": "green", "slot": "A", "type": "both",
         "comment": f"MIX IN: {sa}"},
        {"sec": sec_loop_trigger, "end_sec": None, "color": "aqua", "slot": "E", "type": "both",
         "comment": f"WORD LOOP ({loop_count}x '{loop_word}' -> {sb})"},
        {"sec": sec_b_hook, "end_sec": None, "color": "purple", "slot": "F", "type": "both",
         "comment": f"HANDOFF: {sb} vocal hook"},
        {"sec": sec_b_drop, "end_sec": None, "color": "magenta", "slot": "B", "type": "both",
         "comment": f"DROP: {sb}"},
        {"sec": sec_out_start, "end_sec": None, "color": "red", "slot": "C", "type": "both",
         "comment": f"MIX OUT: {sb}"},
        {"sec": sec_out_done, "end_sec": None, "color": "red", "slot": None, "type": "memory",
         "comment": f"OUT DONE: leave {sb}"},
        {"sec": sec_safety_0, "end_sec": sec_out_start, "color": "orange", "slot": "D", "type": "hot_loop",
         "comment": f"SAFETY LOOP {loop_bars} bars (Pad D)"},
    ]

    # Also write a companion standalone Rekordbox XML next to the rendered file for 1-click import!
    exp_track = ExportTrack(
        id=f"wp_stutter_{fa.id}_{fb.id}",
        title=f"{fa.title} x {fb.title} [{loop_count}x '{loop_word}' Loop Bridge]",
        artist=f"{fa.artist} x {fb.artist}".strip(" x"),
        bpm=round(float(fb.bpm), 2),
        key=fb.key or fa.key,
        length_sec=round(full_audio.shape[1] / float(sr), 2),
        location=str(written),
        first_beat_sec=first_beat_a,
        cues=[ExportCue(c["sec"], c["color"], c["comment"], slot=c["slot"], end_sec=c["end_sec"], kind=c["type"])
              for c in cues],
        tempos=tempos,
    )
    _, xml_bytes = EXPORTERS["rekordbox_xml"](ExportSet(name=f"{sa} x {sb} Wordplay", tracks=[exp_track]))
    xml_out = written.with_suffix(".rekordbox.xml")
    xml_out.write_bytes(xml_bytes)

    return {
        "path": str(written),
        "rekordbox_xml": str(xml_out),
        "kind": "wordplay_stutter_bridge",
        "bridge_style": "wordplay_stutter",
        "a_id": fa.id,
        "b_id": fb.id,
        "title": exp_track.title,
        "artist": exp_track.artist,
        "bpm": exp_track.bpm,
        "key": exp_track.key,
        "loop_word": loop_word,
        "loop_count": loop_count,
        "a_word_source_sec": [round(w_t0, 3), round(w_t1, 3)],
        "loop_starts_at_sec": sec_loop_trigger,
        "b_hook_enters_at_sec": sec_b_hook,
        "b_drop_at_sec": sec_b_drop,
        "b_pickup_lead_ms": round(pickup_lead_sec * 1000.0, 1),
        "duration_sec": round(full_audio.shape[1] / float(sr), 2),
        "tempos": tempos,
        "cues": cues,
    }


def _standard_export_cues(f: TrackFeatures, t_row: dict[str, Any], raw_cues: list[dict],
                          loop_bars: int = 4, custom_pads: Optional[list[dict]] = None) -> list[ExportCue]:
    """Build Memory Cues, A-D Hot Cue Pads, and any custom board pads (e.g. Pad E word loop) for XML export."""
    out: list[ExportCue] = []
    by_role: dict[str, tuple[float, dict]] = {}
    for q in sorted(raw_cues, key=lambda x: (x["bar"], x["beat"])):
        sec = f.time_at(q["bar"], q["beat"])
        if sec is None:
            continue
        sec = max(0.0, sec + float(q.get("offset_ms") or 0) / 1000.0)
        out.append(ExportCue(sec=round(sec, 3), color=q["color"], comment=q["comment"], kind="memory"))
        if q.get("role"):
            by_role[q["role"]] = (sec, q)

    pinned_slots = {str(cp["slot"]).upper() for cp in (custom_pads or [])}
    in_s = by_role.get("in_start") or by_role.get("in")
    land_s = by_role.get("in_done") or by_role.get("in")
    out_s = by_role.get("out_start")
    if in_s and "A" not in pinned_slots:
        out.append(ExportCue(sec=round(in_s[0], 3), color="green", comment="MIX IN", slot="A", kind="hot"))
    if land_s and "B" not in pinned_slots:
        out.append(ExportCue(sec=round(land_s[0], 3), color="magenta", comment="DROP", slot="B", kind="hot"))
    if out_s:
        if "C" not in pinned_slots:
            out.append(ExportCue(sec=round(out_s[0], 3), color="red", comment="MIX OUT", slot="C", kind="hot"))
        if "D" not in pinned_slots and land_s and out_s[0] - land_s[0] >= loop_bars * f.bar_sec:
            l0 = max(land_s[0], out_s[0] - loop_bars * f.bar_sec)
            out.append(ExportCue(sec=round(l0, 3), end_sec=round(out_s[0], 3), color="orange",
                                 comment=f"SAFETY LOOP {loop_bars} bars", slot="D", kind="hot_loop"))

    for cp in (custom_pads or []):
        sl = str(cp["slot"]).upper()
        s0 = round(float(cp["position_sec"]), 3)
        s1 = round(float(cp["loop_end_sec"]), 3) if cp.get("loop_end_sec") is not None else None
        out.append(ExportCue(
            sec=s0, end_sec=s1, color=str(cp.get("color") or "cyan"),
            comment=str(cp.get("comment") or "BOARD PAD"), slot=sl,
            kind="hot_loop" if (s1 is not None and s1 > s0) else "hot",
        ))
    return out


def detect_board_word_loop(
    fa: TrackFeatures,
    fb: TrackFeatures,
    loop_word: str = "girls",
    target_exit_sec: Optional[float] = None,
    b_beat1_sec: Optional[float] = None,
    loop_beats: float = 1.0,
    tempo_source: str = "b",
    stem_quality: str = "fast",
) -> dict[str, Any]:
    """Locate an exact controller-playable Saved Hot Loop (`Pad E`) on `fa` for `loop_word`
    plus pickup-compensated `Pad A` on `fb` — so the DJ performs the loop live on their board!"""
    sep_a = separate_track_stems(fa.id, Path(fa.folder_path), quality=stem_quality)
    sep_b = separate_track_stems(fb.id, Path(fb.folder_path), quality=stem_quality)
    voc_a_path = Path(sep_a["paths"]["vocals"])
    voc_b_path = Path(sep_b["paths"]["vocals"])

    exit_sec = float(target_exit_sec) if target_exit_sec is not None else max(8.0, fa.length - 12.0)
    b1_sec = float(b_beat1_sec) if b_beat1_sec is not None else (float(fb.times[0]) if len(fb.times) else 0.0)
    cached_w = (fa.deep or {}).get("lyric_words") if getattr(fa, "deep", None) else None

    w_t0, w_t1 = _locate_word_near_exit(voc_a_path, loop_word, exit_sec, cached_words=cached_w)
    ref_bpm = float(fb.bpm) if tempo_source == "b" else float(fa.bpm)
    beat_len = (60.0 / max(40.0, ref_bpm)) * float(loop_beats)
    # Use the exact beat length (or natural word span if tightly close) so holding Pad E stays dead-on pulse!
    loop_end = round(w_t0 + beat_len, 3)

    pickup_sec = _find_vocal_pickup_lead_sec(voc_b_path, b1_sec)
    b_cue = round(max(0.0, b1_sec - pickup_sec), 3)
    return {
        "loop_word": loop_word,
        "word_start_sec": round(w_t0, 3),
        "word_end_sec": round(w_t1, 3),
        "loop_start_sec": round(w_t0, 3),
        "loop_end_sec": loop_end,
        "loop_bpm": round(ref_bpm, 2),
        "loop_beats": float(loop_beats),
        "b_beat1_sec": round(b1_sec, 3),
        "b_cue_sec": b_cue,
        "b_pickup_ms": round(pickup_sec * 1000.0, 1),
        "stem_quality": sep_a.get("quality", stem_quality),
    }


def simulate_board_transition_wav(
    fa: TrackFeatures,
    fb: TrackFeatures,
    out_path: str | Path,
    *,
    mode: str = "word_loop",
    loop_start_sec: Optional[float] = None,
    loop_end_sec: Optional[float] = None,
    loop_repeats: int = 5,
    a_cut_sec: Optional[float] = None,
    b_cue_sec: Optional[float] = None,
    overlap_sec: float = 0.0,
    a_low_cut: bool = False,
    b_clean_intro: bool = False,
    strip_stems: tuple[str, ...] = ("drums", "bass"),
    preroll_sec: float = 5.5,
    postroll_sec: float = 12.0,
    sr: int = STUDIO_SR,
) -> dict[str, Any]:
    """Simulate 100% authentic LIVE controller execution on `fa -> fb` (`< 1s` render):
    * `mode='word_loop'`: Plays Deck 1's actual track audio into `loop_start_sec`, repeats the saved
      controller loop `[loop_start_sec .. loop_end_sec]` `loop_repeats` times (exact CDJ/DDJ loop buffer
      with 4ms anti-click zero-crossing), then triggers Deck 2 at `b_cue_sec` and cuts Deck 1's fader!
    * `mode='cut'` or `'blend'`: Simulates live fader cut or EQ bass-swap blend (with optional Option A
      Stem-Clean Intro on Deck 2 so you hear how `[Stem-Clean Intro]` cleans up the blend!).
    """
    master_a, sr = decode_stereo(Path(fa.folder_path), target_sr=sr)
    master_b, sr = decode_stereo(Path(fb.folder_path), target_sr=sr)
    if b_clean_intro:
        sep_b = separate_track_stems(fb.id, Path(fb.folder_path), quality="fast", sr=sr)
        for s_name in strip_stems:
            if s_name in sep_b["paths"]:
                st_arr, _ = decode_stereo(sep_b["paths"][s_name], target_sr=sr)
                m_len = min(master_b.shape[1], st_arr.shape[1])
                master_b[:, :m_len] -= st_arr[:, :m_len] * 0.94

    b_gain = float(np.clip(match_loudness_gain(master_b, master_a), 0.88, 1.18))
    master_b = master_b * b_gain

    b0_sec = float(b_cue_sec) if b_cue_sec is not None else (float(fb.times[0]) if len(fb.times) else 0.0)
    ib0 = max(0, int(round(b0_sec * sr)))
    ib1 = min(master_b.shape[1], int(round((b0_sec + postroll_sec + max(0.0, overlap_sec)) * sr)))
    seg_b = master_b[:, ib0:ib1].copy()

    if mode == "word_loop" and loop_start_sec is not None and loop_end_sec is not None and loop_end_sec > loop_start_sec + 0.08:
        ls = float(loop_start_sec)
        le = float(loop_end_sec)
        t_pre = max(0.0, ls - preroll_sec)
        ia_pre = int(round(t_pre * sr))
        ia_ls = _snap_zero_crossing(master_a.mean(0), min(master_a.shape[1] - 1, int(round(ls * sr))))
        ia_le = _snap_zero_crossing(master_a.mean(0), min(master_a.shape[1], int(round(le * sr))))
        pre_a = master_a[:, ia_pre:ia_ls].copy()
        loop_chunk = master_a[:, ia_ls:max(ia_ls + 256, ia_le)].copy()
        if a_low_cut:
            loop_chunk = apply_pedalboard_fx(loop_chunk, sr=sr, hp_hz=210.0)
        # Micro 4ms edge cross-taper just like Pioneer CDJ/Rekordbox loop engine
        xf = min(loop_chunk.shape[1] // 6, int(0.004 * sr))
        if xf > 2:
            loop_chunk[:, :xf] *= np.linspace(0.0, 1.0, xf, dtype=np.float32)[None, :]
            loop_chunk[:, -xf:] *= np.linspace(1.0, 0.0, xf, dtype=np.float32)[None, :]
        reps = max(1, min(16, int(loop_repeats)))
        looped = np.tile(loop_chunk, (1, reps))
        if seg_b.shape[1] > 16:
            fb_in = min(seg_b.shape[1] // 4, int(0.006 * sr))
            seg_b[:, :fb_in] *= np.linspace(0.0, 1.0, fb_in, dtype=np.float32)[None, :]
        out = np.concatenate([pre_a, looped, seg_b], axis=1)
        handoff_sec = round((pre_a.shape[1] + looped.shape[1]) / float(sr), 3)
    else:
        cut_s = float(a_cut_sec) if a_cut_sec is not None else max(8.0, fa.length - 12.0)
        ov_s = max(0.0, float(overlap_sec)) if mode == "blend" else 0.0
        t_pre = max(0.0, cut_s - ov_s - preroll_sec)
        ia0 = int(round(t_pre * sr))
        ia1 = min(master_a.shape[1], int(round(cut_s * sr)))
        seg_a = master_a[:, ia0:ia1].copy()
        if mode == "blend" and ov_s > 0.25 and seg_a.shape[1] > int(ov_s * sr) and seg_b.shape[1] > int(ov_s * sr):
            # Sync Track B rate to Track A across blend if within +-8%
            rate = float(fa.bpm) / max(40.0, float(fb.bpm))
            if 0.90 <= rate <= 1.10 and abs(rate - 1.0) >= 0.004:
                seg_b = studio_stretch_stereo(seg_b, sr=sr, rate=rate)
            ov_n = min(int(round(ov_s * sr)), seg_a.shape[1] // 2, seg_b.shape[1] // 2)
            a_solo = seg_a[:, :-ov_n]
            a_ov = seg_a[:, -ov_n:].copy()
            b_ov = apply_pedalboard_fx(seg_b[:, :ov_n].copy(), sr=sr, hp_hz=185.0)
            w_out = np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, ov_n, dtype=np.float32))[None, :]
            w_in = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, ov_n, dtype=np.float32))[None, :]
            out = np.concatenate([a_solo, a_ov * w_out + b_ov * w_in, seg_b[:, ov_n:]], axis=1)
            handoff_sec = round(seg_a.shape[1] / float(sr), 3)
        else:
            fo = min(seg_a.shape[1] // 6, int(0.012 * sr))
            if fo > 2:
                seg_a[:, -fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[None, :]
            out = np.concatenate([seg_a, seg_b], axis=1)
            handoff_sec = round(seg_a.shape[1] / float(sr), 3)

    fi = min(out.shape[1] // 8, int(0.08 * sr))
    fo_end = min(out.shape[1] // 8, int(0.12 * sr))
    if fi > 4:
        out[:, :fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[None, :]
    if fo_end > 4:
        out[:, -fo_end:] *= np.linspace(1.0, 0.0, fo_end, dtype=np.float32)[None, :]
    written = write_audio_stereo(Path(out_path), out, sr=sr)
    return {
        "path": str(written),
        "mode": mode,
        "handoff_at_sec": handoff_sec,
        "duration_sec": round(out.shape[1] / float(sr), 2),
    }
