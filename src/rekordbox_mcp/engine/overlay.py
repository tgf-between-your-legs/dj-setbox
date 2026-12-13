"""Waveform + timestamped lyric cross-correlation, single-track X-ray, shared-clock transition
overlay, and anomaly discovery lenses.

Philosophy:
- Never force brittle `if X then Y` rules over musical nuance.
- Line up the 150 fps 3-band waveform (`PWV7`: low/mid/high), vocal detector (`PVDI`), micro-rhythm
  transients, and beat grid (`PQTZ`) directly against timestamped words/lines so the DJ or MCP agent
  can *see* hooks, pre-beat pickups, MV skits, remix chops, lyric clashes, and call-and-response
  handoffs on a shared timeline.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .audio import _STOPWORDS, clean_track_query, is_local_audio, parse_lrc, transcribe_lyrics_whisper
from .features import (
    DROP_ROLES,
    MIC_FLUX,
    MIC_KICK,
    ROW_HIGH,
    ROW_LOW,
    ROW_MID,
    ROW_VOCAL,
    WAVE_FPS,
    TrackFeatures,
    check_grid,
    find_drops,
    raw_tags,
)


@dataclass
class HighResEnvelope:
    dt: float
    times: np.ndarray   # (T,) seconds
    low: np.ndarray     # (T,) 0..1
    mid: np.ndarray     # (T,) 0..1
    high: np.ndarray    # (T,) 0..1
    kick: np.ndarray    # (T,) 0..1
    vocal: np.ndarray   # (T,) 0..1 (PVDI + vocal-band sustain)
    pvdi: np.ndarray    # (T,) 0..1 raw PVDI voice presence


def sec_to_bar_pos(f: TrackFeatures, sec: float) -> float:
    """Convert `sec` into 1-based continuous bar position (`20.0` = bar 20 beat 1, `20.5` = bar 20 beat 3)."""
    if f.n_bars < 1:
        return 1.0
    bs = np.array([float(f.times[j]) for j in f.db], float)
    if sec <= bs[0]:
        return max(0.25, 1.0 + (sec - bs[0]) / max(0.25, f.bar_sec))
    idx = int(np.searchsorted(bs, sec, side="right")) - 1
    if idx >= len(bs) - 1:
        return float(len(bs)) + (sec - bs[-1]) / max(0.25, f.bar_sec)
    span = max(0.1, bs[idx + 1] - bs[idx])
    return float(idx + 1) + (sec - bs[idx]) / span


def bar_pos_to_sec(f: TrackFeatures, bar_pos: float) -> float:
    """Convert 1-based fractional `bar_pos` (`20.5` = halfway through bar 20) into track seconds."""
    if f.n_bars < 1:
        return max(0.0, (bar_pos - 1.0) * f.bar_sec)
    bs = np.array([float(f.times[j]) for j in f.db], float)
    if bar_pos <= 1.0:
        return max(0.0, float(bs[0]) + (bar_pos - 1.0) * f.bar_sec)
    b_int = int(bar_pos)
    frac = bar_pos - b_int
    if b_int >= len(bs):
        return float(bs[-1]) + ((bar_pos - len(bs)) * f.bar_sec)
    span = float(bs[b_int] - bs[b_int - 1])
    return float(bs[b_int - 1]) + frac * span


def fmt_bar_beat(bar_pos: float) -> str:
    """Format fractional bar (`20.0`, `20.5`, `20.25`) as readable `bar.beat` (`20.1`, `20.3`, `20:2.8`)."""
    b = max(1, int(bar_pos + 1e-6))
    frac = max(0.0, bar_pos - b)
    beat = 1.0 + frac * 4.0
    if abs(beat - round(beat)) < 0.14:
        bi = int(round(beat))
        if bi >= 5:
            return f"{b + 1}.1"
        return f"{b}.{bi}"
    return f"{b}:{beat:.1f}"


def load_highres_envelopes(f: TrackFeatures, lib: Any = None, dt: float = 0.04) -> HighResEnvelope:
    """Build a uniform `dt`-second (25 Hz default) 3-band + kick + vocal envelope from ANLZ or TrackFeatures."""
    dur = max(float(f.length or 0.0), (float(f.times[-1]) + f.beat_sec) if len(f.times) else 4.0)
    n = max(8, int(np.ceil(dur / dt)))
    grid_t = np.arange(n, dtype=float) * dt

    # Beat-level kick interpolation (always available on TrackFeatures)
    bt = f.times.astype(float) if len(f.times) else np.array([0.0, dur])
    if len(bt) >= 2 and f.micro is not None and len(f.micro) == len(bt):
        kick = np.interp(grid_t, bt, np.clip(f.micro[:, MIC_KICK], 0.0, 1.0))
    else:
        kick = np.zeros(n, dtype=float)

    # 0) Prefer cached 25 Hz separated 4-stem envelopes (`RoFormer`/`HDemucs`) when available!
    if is_local_audio(f.folder_path):
        try:
            from .stems import load_cached_stem_envelopes
            st = load_cached_stem_envelopes(f.id, f.folder_path)
            if st is not None and "times" in st and len(st["times"]) >= 8:
                st_t = st["times"]
                lo = np.clip(np.interp(grid_t, st_t, st["bass"]), 0.0, 1.0)
                mi = np.clip(np.interp(grid_t, st_t, st["other"]), 0.0, 1.0)
                hi = np.clip(np.interp(grid_t, st_t, st["drums"]), 0.0, 1.0)
                voc_s = np.clip(np.interp(grid_t, st_t, st["vocals"]), 0.0, 1.0)
                kk_s = np.clip(np.interp(grid_t, st_t, st.get("kick", st["drums"])), 0.0, 1.0)
                return HighResEnvelope(dt=dt, times=grid_t, low=lo, mid=mi, high=hi,
                                       kick=kk_s, vocal=voc_s, pvdi=voc_s)
        except Exception:
            pass

    # Try direct 150 fps PWV7 + PVDI from ANLZ0000.2EX when library handle is provided
    if lib is not None:
        try:
            c = lib.content(f.id)
            d = lib._anlz_dir(c)
            p2 = d / "ANLZ0000.2EX" if d else None
            if p2 and p2.is_file():
                tags = raw_tags(p2)
                if "PWV7" in tags:
                    wave = np.frombuffer(tags["PWV7"][1], np.uint8).reshape(-1, 3).astype(float)
                    wt = np.arange(len(wave), dtype=float) / float(WAVE_FPS)
                    p95 = [max(25.0, float(x)) for x in (f.raw_p95 or [180.0, 180.0, 180.0])]
                    lo = np.clip(np.interp(grid_t, wt, wave[:, 0] / p95[0]), 0.0, 1.0)
                    mi = np.clip(np.interp(grid_t, wt, wave[:, 1] / p95[1]), 0.0, 1.0)
                    hi = np.clip(np.interp(grid_t, wt, wave[:, 2] / p95[2]), 0.0, 1.0)
                    if "PVDI" in tags:
                        hdr, body = tags["PVDI"]
                        hop, sr = struct.unpack(">IH", hdr[12:18])
                        v_raw = np.frombuffer(body, np.uint8).astype(float)
                        vfps = float(sr) / max(1.0, float(hop))
                        vt = np.arange(len(v_raw), dtype=float) / vfps
                        pvdi = np.clip(np.interp(grid_t, vt, np.clip((v_raw - 1.0) / 3.0, 0.0, 1.0)), 0.0, 1.0)
                    else:
                        pvdi = np.interp(grid_t, bt, np.clip(f.beat[:, 3], 0.0, 1.0)) if len(bt) == len(f.beat) else np.zeros(n)
                    vocal_band = np.clip(mi - 0.30 * kick, 0.0, 1.0)
                    vocal = np.clip(0.75 * pvdi + 0.25 * vocal_band, 0.0, 1.0)
                    return HighResEnvelope(dt=dt, times=grid_t, low=lo, mid=mi, high=hi, kick=kick, vocal=vocal, pvdi=pvdi)
        except Exception:
            pass

    # Fallback: interpolate beat-level features from TrackFeatures (works on synthetic & offline tests)
    if len(bt) >= 2 and len(f.beat) == len(bt):
        lo = np.clip(np.interp(grid_t, bt, f.beat[:, 0]), 0.0, 1.0)
        mi = np.clip(np.interp(grid_t, bt, f.beat[:, 1]), 0.0, 1.0)
        hi = np.clip(np.interp(grid_t, bt, f.beat[:, 2]), 0.0, 1.0)
        pvdi = np.clip(np.interp(grid_t, bt, f.beat[:, 3]), 0.0, 1.0)
    else:
        lo = np.zeros(n); mi = np.zeros(n); hi = np.zeros(n); pvdi = np.zeros(n)
    vocal = np.clip(0.78 * pvdi + 0.22 * np.clip(mi - 0.30 * kick, 0.0, 1.0), 0.0, 1.0)
    return HighResEnvelope(dt=dt, times=grid_t, low=lo, mid=mi, high=hi, kick=kick, vocal=vocal, pvdi=pvdi)


def _estimate_line_dur(txt: str, gap_to_next: float, bar_sec: float) -> float:
    n_words = max(1, len(re.findall(r"\S+", txt)))
    est = 0.24 + 0.25 * n_words
    return float(np.clip(min(est, gap_to_next * 0.88), 0.35, min(max(0.45, gap_to_next - 0.05), 3.6 * bar_sec)))


def _gate_corr(times: np.ndarray, vocal_sig: np.ndarray, spans: list[tuple[float, float]], shift_sec: float) -> float:
    """Normalized correlation between shifted lyric spans `[t0 + shift, t1 + shift]` and `vocal_sig`."""
    if not spans or len(times) < 4:
        return 0.0
    dt = times[1] - times[0]
    n = len(times)
    gate = np.zeros(n, dtype=float)
    for t0, t1 in spans:
        i0 = int(round((t0 + shift_sec) / dt))
        i1 = int(round((t1 + shift_sec) / dt))
        if i1 <= 0 or i0 >= n:
            continue
        gate[max(0, i0):min(n, max(i0 + 1, i1))] = 1.0
    gn = float(np.linalg.norm(gate))
    vn = float(np.linalg.norm(vocal_sig))
    if gn <= 1e-6 or vn <= 1e-6:
        return 0.0
    return float(np.dot(gate, vocal_sig) / (gn * vn))


def align_lyrics_to_waveform(f: TrackFeatures, lrc_text: str, words: Optional[list[dict[str, Any]]] = None,
                             lib: Any = None, auto_shift: bool = True) -> dict[str, Any]:
    """Cross-correlate and refine timestamped lyrics against `f`'s `PWV7` + `PVDI` vocal/waveform curves."""
    parsed = parse_lrc(lrc_text)
    if not parsed or f.n_bars < 2:
        return {}

    env = load_highres_envelopes(f, lib=lib, dt=0.04)
    bar_starts = np.array([float(f.times[j]) for j in f.db], float)
    raw_spans: list[tuple[float, float]] = []
    for idx, (t0, txt) in enumerate(parsed):
        gap = (parsed[idx + 1][0] - t0) if idx + 1 < len(parsed) else max(2.0, min(4.0, f.length - t0))
        dur = _estimate_line_dur(txt, max(0.4, gap), f.bar_sec)
        raw_spans.append((t0, t0 + dur))

    global_shift = 0.0
    piecewise_shifts: list[dict[str, Any]] = []
    line_shifts = [0.0] * len(parsed)
    has_vocal_curve = float(env.pvdi.max()) >= 0.15

    if auto_shift and words is None and has_vocal_curve and len(parsed) >= 3:
        zero_corr = _gate_corr(env.times, env.vocal, raw_spans, 0.0)
        lags = np.arange(-24.0, 42.01, 0.12)
        best_s = -1.0
        best_lag = 0.0
        for lag in lags:
            sc = _gate_corr(env.times, env.vocal, raw_spans, float(lag))
            # Mild zero-lag prior so already-aligned tracks never jitter unless an offset clearly locks better
            prior = 0.06 * np.exp(-((lag / 2.5) ** 2))
            if sc + prior > best_s:
                best_s = sc + prior
                best_lag = float(lag)
        # Fine search around best_lag at 20ms resolution
        for lag in np.arange(best_lag - 0.36, best_lag + 0.37, 0.02):
            sc = _gate_corr(env.times, env.vocal, raw_spans, float(lag))
            prior = 0.06 * np.exp(-((lag / 2.5) ** 2))
            if sc + prior > best_s:
                best_s = sc + prior
                best_lag = float(lag)
        raw_best_corr = _gate_corr(env.times, env.vocal, raw_spans, best_lag)
        if abs(best_lag) >= 0.30 and raw_best_corr >= zero_corr + 0.09:
            global_shift = round(best_lag, 3)

        # Piecewise phrase-block alignment to catch mid-song MV skits or Radio/Remix edits
        block_size = 6
        running_shift = global_shift
        for b0 in range(0, len(parsed), block_size):
            b1 = min(len(parsed), b0 + block_size)
            sub_spans = raw_spans[b0:b1]
            if len(sub_spans) < 2:
                for k in range(b0, b1):
                    line_shifts[k] = running_shift
                continue
            # Evaluate keeping running_shift vs shifting (e.g. +20s MV bridge skit or -16s radio cut)
            t_win_start = max(0.0, sub_spans[0][0] + running_shift - 8.0)
            t_win_end = min(env.times[-1], sub_spans[-1][1] + running_shift + 34.0)
            mask = (env.times >= t_win_start) & (env.times <= t_win_end)
            if mask.sum() >= 25:
                sub_t = env.times[mask]
                sub_v = env.vocal[mask]
                keep_sc = _gate_corr(sub_t, sub_v, [(a - sub_t[0], b - sub_t[0]) for a, b in sub_spans], running_shift)
                best_loc = running_shift
                best_loc_sc = keep_sc
                for cand_lag in np.arange(running_shift - 18.0, running_shift + 32.01, 0.20):
                    sc = _gate_corr(sub_t, sub_v, [(a - sub_t[0], b - sub_t[0]) for a, b in sub_spans], float(cand_lag))
                    if sc > best_loc_sc + 0.14:
                        best_loc_sc = sc
                        best_loc = float(cand_lag)
                if abs(best_loc - running_shift) >= 1.5:
                    at_sec = max(0.0, sub_spans[0][0] + best_loc)
                    at_bar = int(round(sec_to_bar_pos(f, at_sec)))
                    delta = round(best_loc - running_shift, 2)
                    piecewise_shifts.append({
                        "at_bar": max(1, min(f.n_bars, at_bar)),
                        "from_offset_sec": round(running_shift, 2),
                        "to_offset_sec": round(best_loc, 2),
                        "delta_sec": delta,
                        "kind": "inserted_section_or_skit" if delta > 0 else "cut_or_shortened_section",
                    })
                    running_shift = round(best_loc, 3)
            for k in range(b0, b1):
                line_shifts[k] = running_shift
    else:
        line_shifts = [0.0] * len(parsed)

    # Build waveform-refined lyric lines + word-level spans
    lyric_lines: list[dict[str, Any]] = []
    lyric_words: list[dict[str, Any]] = list(words) if words else []
    synthesize_words = not bool(lyric_words)

    for idx, (raw_t0, txt) in enumerate(parsed):
        sh = line_shifts[idx]
        t0 = max(0.0, raw_t0 + sh)
        next_t0 = (parsed[idx + 1][0] + line_shifts[idx + 1]) if idx + 1 < len(parsed) else min(f.length, t0 + 4.0)
        gap = max(0.35, next_t0 - t0)
        est_dur = _estimate_line_dur(txt, gap, f.bar_sec)

        if words:
            # Anchor line start/end to exact Whisper words inside this line's window
            line_ws = [w for w in words if t0 - 0.15 <= w["start"] <= next_t0 - 0.02]
            if line_ws:
                t_start = float(line_ws[0]["start"])
                t_end = float(line_ws[-1]["end"])
            else:
                t_start, t_end = t0, min(f.length, t0 + est_dur)
        elif has_vocal_curve:
            t_start = t0
            if auto_shift and lib is not None:
                # Only pull t_start slightly earlier if high-res ANLZ PVDI shows consonant pickup before t0
                i0 = int(np.clip(round(t0 / env.dt), 0, len(env.vocal) - 1))
                w_lo = max(0, int(round((t0 - 0.25) / env.dt)))
                if w_lo < i0 and env.vocal[i0] >= 0.40 and env.vocal[w_lo] < 0.20:
                    above = np.where(env.vocal[w_lo:i0] >= 0.38)[0]
                    if len(above):
                        t_start = round((w_lo + int(above[0])) * env.dt, 3)
            # Walk forward along actual vocal contour: stop when voice drops to breath/silence,
            # or sustain across held notes while PVDI stays active!
            min_end = t_start + max(0.32, min(est_dur * 0.55, 1.2))
            sustain_cap = max(est_dur, min(gap * 0.78, 3.6 * f.bar_sec))
            max_end = min(f.length, max(min_end + 0.05, min(next_t0 - 0.08, t_start + sustain_cap)))
            s_idx = int(np.clip(round(min_end / env.dt), 0, len(env.vocal) - 1))
            e_idx = int(np.clip(round(max_end / env.dt), s_idx + 1, len(env.vocal)))
            t_end = max_end
            run_quiet = 0
            found_gap = False
            for k in range(s_idx, e_idx):
                if env.vocal[k] < 0.22:
                    run_quiet += 1
                    if run_quiet >= 5:  # >= 200ms vocal silence = phrase finished!
                        t_end = round((k - run_quiet + 1) * env.dt, 3)
                        found_gap = True
                        break
                else:
                    run_quiet = 0
            if not found_gap and float(env.vocal[s_idx:e_idx].mean()) < 0.30:
                t_end = min(max_end, t_start + est_dur)
            t_end = max(t_start + 0.28, t_end)
        else:
            t_start = t0
            t_end = min(f.length if f.length > 0 else t0 + est_dur, t0 + est_dur)

        i_s = int(np.clip(round(t_start / env.dt), 0, len(env.vocal) - 1))
        i_e = int(np.clip(round(t_end / env.dt), i_s + 1, len(env.vocal)))
        v_conf = float(env.vocal[i_s:i_e].mean()) if i_e > i_s else 0.0
        b_s = round(sec_to_bar_pos(f, t_start), 3)
        b_e = round(sec_to_bar_pos(f, t_end), 3)
        lyric_lines.append({
            "start": round(t_start, 3),
            "end": round(t_end, 3),
            "bar_start": b_s,
            "bar_end": b_e,
            "text": txt,
            "vocal_conf": round(v_conf, 2),
        })

        if synthesize_words:
            tokens = [tok for tok in re.split(r"\s+", txt.strip()) if tok]
            if tokens:
                weights = [max(1.5, float(len(re.sub(r"[^\w]", "", tok)))) for tok in tokens]
                tot_w = sum(weights)
                cur = t_start
                span_dur = max(0.20, t_end - t_start)
                for tok, wt in zip(tokens, weights):
                    wd = span_dur * (wt / tot_w)
                    lyric_words.append({
                        "start": round(cur, 3),
                        "end": round(cur + wd, 3),
                        "word": tok,
                        "prob": round(v_conf, 2),
                    })
                    cur += wd

    # Overall waveform-to-lyric lock score (0..1)
    aligned_spans = [(ln["start"], ln["end"]) for ln in lyric_lines]
    lock_score = round(_gate_corr(env.times, env.vocal, aligned_spans, 0.0), 3) if has_vocal_curve else 0.5

    # Detect unmatched vocal windows (>= 3 consecutive bars where PVDI hears voice, 0 aligned lyrics)
    covered_bars: set[int] = set()
    for ln in lyric_lines:
        for b in range(max(1, int(ln["bar_start"])), min(f.n_bars, int(np.ceil(ln["bar_end"]))) + 1):
            covered_bars.add(b)
    unmatched_windows: list[dict[str, Any]] = []
    u_start = None
    for b in range(1, f.n_bars + 2):
        is_unmatched = b <= f.n_bars and (f.row(b)[ROW_VOCAL] or 0) >= 50 and b not in covered_bars
        if is_unmatched and u_start is None:
            u_start = b
        elif not is_unmatched and u_start is not None:
            if b - u_start >= 3:
                mean_low = f.win(u_start, b, ROW_LOW)
                unmatched_windows.append({
                    "from_bar": u_start,
                    "to_bar": b - 1,
                    "bars": b - u_start,
                    "from_sec": round(bar_pos_to_sec(f, float(u_start)), 2),
                    "to_sec": round(bar_pos_to_sec(f, float(b)), 2),
                    "kind": "dialogue_skit_or_acapella" if mean_low < 32.0 else "vocal_chop_or_remix_section",
                    "low_avg": round(mean_low, 1),
                    "vocal_avg": round(f.win(u_start, b, ROW_VOCAL), 1),
                })
            u_start = None

    # Populate bar buckets, mid-sentence danger bars, pre-bar vocal pickups, hook words & sub-bar cut pockets
    by_bar: dict[str, str] = {}
    mid_sentence: set[int] = set()
    pickups_ms: dict[str, int] = {}
    words_counter: dict[str, int] = {}
    word_cut_pockets: list[dict[str, Any]] = []

    for idx, ln in enumerate(lyric_lines):
        t0, t_end, txt = ln["start"], ln["end"], ln["text"]
        b_near = int(np.argmin(np.abs(bar_starts - t0))) + 1
        delta_ms = (t0 - bar_starts[b_near - 1]) * 1000.0
        if -900.0 <= delta_ms <= -35.0:
            pickups_ms[str(b_near)] = int(round(delta_ms - 25.0))
        b_start = max(1, int(np.searchsorted(bar_starts, t0 + 0.08, side="right")))
        by_bar[str(b_start)] = (by_bar.get(str(b_start), "") + " / " + txt).strip(" /")
        for b in range(b_start + 1, f.n_bars + 1):
            bs = bar_starts[b - 1]
            if t0 + 0.35 < bs < t_end - 0.22:
                mid_sentence.add(b)
            elif bs >= t_end:
                break
        # Check if a phrase finishes cleanly with >= 0.45s breath pocket right after (prime punchline cut!)
        next_start = lyric_lines[idx + 1]["start"] if idx + 1 < len(lyric_lines) else f.length
        if next_start - t_end >= 0.45 and len(word_cut_pockets) < 24:
            last_words = " ".join(txt.split()[-4:])
            word_cut_pockets.append({
                "bar_pos": ln["bar_end"],
                "bar_beat": fmt_bar_beat(ln["bar_end"]),
                "sec": ln["end"],
                "gap_after_sec": round(next_start - t_end, 2),
                "ending_phrase": last_words,
            })
        for w in re.findall(r"[a-zA-Z'\uac00-\ud7a3]{2,}", txt.lower()):
            w_clean = w.strip("'")
            if (len(w_clean) >= 4 or any("\uac00" <= ch <= "\ud7a3" for ch in w_clean)) and w_clean not in _STOPWORDS:
                words_counter[w_clean] = words_counter.get(w_clean, 0) + 1

    cleaned_title = clean_track_query(f.title or "", f.artist or "")["title"]
    for w in re.findall(r"[a-zA-Z\uac00-\ud7a3]{3,}", cleaned_title.lower()):
        if (len(w) >= 4 or any("\uac00" <= ch <= "\ud7a3" for ch in w)) and w not in _STOPWORDS:
            words_counter[w] = words_counter.get(w, 0) + 3
    hooks = [k for k, _ in sorted(words_counter.items(), key=lambda kv: -kv[1])[:10]]

    return {
        "line_count": len(lyric_lines),
        "lyrics_by_bar": by_bar,
        "lyrics_mid_sentence": sorted(mid_sentence),
        "lyric_pickups_ms": pickups_ms,
        "hook_words": hooks,
        "lyric_lines": lyric_lines,
        "lyric_words": lyric_words[:600],
        "word_cut_pockets": word_cut_pockets,
        "lyric_alignment": {
            "global_offset_sec": round(global_shift, 2),
            "lock_score": lock_score,
            "piecewise_shifts": piecewise_shifts,
            "unmatched_vocal_windows": unmatched_windows,
        },
    }


def _words_in_window(deep: Optional[dict[str, Any]], t0: float, t1: float) -> str:
    """Return exact timestamped words (or line slice) sung during `[t0, t1)`."""
    if not deep:
        return ""
    words = deep.get("lyric_words") or []
    if words:
        picked = [w["word"] for w in words
                  if float(w["end"]) > t0 + 0.03 and float(w["start"]) < t1 - 0.03]
        if picked:
            return " ".join(picked)
    lines = deep.get("lyric_lines") or []
    picked_l = [ln["text"] for ln in lines
                if float(ln["end"]) > t0 + 0.05 and float(ln["start"]) < t1 - 0.05]
    return " / ".join(picked_l)


def _mini_meter(lo: int, mi: int, hi: int, vo: int) -> str:
    """Compact ASCII 3-band + vocal spark meter (`L88 M72 H54 V85`)."""
    v_tag = f"V{vo:02d}*" if vo >= 45 else f"v{vo:02d} "
    return f"L{lo:02d} M{mi:02d} H{hi:02d} {v_tag}"


def overlay_track(f: TrackFeatures, lib: Any = None, start_bar: int = 1, end_bar: Optional[int] = None,
                  subdiv: int = 1) -> dict[str, Any]:
    """Single-track X-ray lining up `PWV7` 3-band waveform + `PVDI` vocal + beat grid + timestamped lyrics."""
    subdiv = max(1, min(8, int(subdiv)))
    b0 = max(1, int(start_bar))
    b1 = min(f.n_bars, int(end_bar or f.n_bars))
    env = load_highres_envelopes(f, lib=lib, dt=0.04)
    deep = f.deep or {}
    align_info = deep.get("lyric_alignment") or {}
    unmatched_bars = {
        b for w in (align_info.get("unmatched_vocal_windows") or [])
        for b in range(int(w["from_bar"]), int(w["to_bar"]) + 1)
    }
    drop_bars = {d["bar"]: d for d in find_drops(f, top=8)}
    pickups = deep.get("lyric_pickups_ms") or {}

    rows: list[dict[str, Any]] = []
    ascii_lines: list[str] = [
        f"Bar.Bt |  Time  | Role             | Waveform (L/M/H/Vox) | Timestamped Lyrics & Events",
        f"-------+--------+------------------+----------------------+------------------------------------------------",
    ]

    for b in range(b0, b1 + 1):
        _, cam = f.key_at_bar(b)
        role = f.role(b)
        for s in range(subdiv):
            bp0 = float(b) + s / float(subdiv)
            bp1 = float(b) + (s + 1) / float(subdiv)
            t0 = bar_pos_to_sec(f, bp0)
            t1 = bar_pos_to_sec(f, bp1)
            i0 = int(np.clip(round(t0 / env.dt), 0, len(env.low) - 1))
            i1 = int(np.clip(round(t1 / env.dt), i0 + 1, len(env.low)))
            lo = int(round(float(env.low[i0:i1].mean()) * 100))
            mi = int(round(float(env.mid[i0:i1].mean()) * 100))
            hi = int(round(float(env.high[i0:i1].mean()) * 100))
            kk = int(round(float(env.kick[i0:i1].mean()) * 100))
            vo = int(round(float(env.vocal[i0:i1].mean()) * 100))
            lyr = _words_in_window(deep, t0, t1)

            events: list[str] = []
            if s == 0 and b in drop_bars:
                events.append(f"DROP ({drop_bars[b]['drop_type']})")
            if s == 0 and str(b) in pickups:
                events.append(f"PICKUP {pickups[str(b)]}ms")
            elif s == subdiv - 1 and str(b + 1) in pickups:
                events.append(f"->PICKUP({b + 1}) {pickups[str(b + 1)]}ms")
            if b in unmatched_bars and vo >= 45 and not lyr:
                events.append("UNMATCHED_VOICE")

            pos_lbl = str(b) if subdiv == 1 else fmt_bar_beat(bp0)
            mmss = f"{int(t0 // 60)}:{t0 % 60:05.2f}"
            rows.append({
                "pos": pos_lbl, "bar": b, "sec": round(t0, 2), "time": mmss,
                "role": role, "camelot": cam,
                "low": lo, "mid": mi, "high": hi, "kick": kk, "vocal": vo,
                "lyrics": lyr, "events": events,
            })
            ev_txt = (" [" + ", ".join(events) + "]") if events else ""
            lyr_txt = f'"{lyr}"' if lyr else ""
            ascii_lines.append(
                f"{pos_lbl:>6} | {mmss:>6} | {role[:16]:<16} | {_mini_meter(lo, mi, hi, vo)} | {lyr_txt}{ev_txt}"
            )

    return {
        "track": {"id": f.id, "title": f.title, "artist": f.artist, "bpm": f.bpm,
                  "camelot": f.camelot, "groove": f.groove_type, "bars": f.n_bars},
        "lyric_source": deep.get("lyric_source"),
        "lyric_alignment": align_info,
        "word_cut_pockets": [p for p in (deep.get("word_cut_pockets") or []) if b0 <= p["bar_pos"] <= b1 + 1],
        "subdiv": subdiv,
        "timeline": rows,
        "ascii_xray": "\n".join(ascii_lines[:180]),
    }


def overlay_transition(fa: TrackFeatures, fb: TrackFeatures, tx: dict[str, Any], lib: Any = None,
                       subdiv: int = 2, explore_shifts: bool = True) -> dict[str, Any]:
    """Stack Track A (outgoing) and Track B (incoming) waveforms + EQ + timestamped lyrics on one mix clock."""
    subdiv = max(1, min(4, int(subdiv)))
    fam = str(tx.get("family") or "cut")
    tech = str(tx.get("technique") or ("bassswap" if fam == "blend" else "dropswap"))
    ov = int(tx.get("overlap") or (8 if fam == "blend" else 0))
    out_start = int(tx.get("out_start") or max(1, int(tx["out_done"]) - max(ov, 4)))
    out_done = int(tx["out_done"])
    b_land = int(tx["b_land"])
    b_in = int(tx.get("b_in") or (max(1, b_land - ov) if fam == "blend" else b_land))
    b_pickup_ms = int(tx.get("b_pickup_ms") or fb.pickup_offset_ms(b_in))

    env_a = load_highres_envelopes(fa, lib=lib, dt=0.04)
    env_b = load_highres_envelopes(fb, lib=lib, dt=0.04)
    da, db_deep = fa.deep or {}, fb.deep or {}

    pre_bars = 4
    post_bars = 4
    step = 1.0 / float(subdiv)

    # Build aligned bar-pair slots: (phase, a_bar_pos | None, b_bar_pos | None, a_low_eq, b_low_eq)
    slots: list[tuple[str, Optional[float], Optional[float], float, float]] = []
    if fam == "blend" and ov > 0:
        total_bars = pre_bars + ov + post_bars
        for k in range(total_bars * subdiv):
            rel = k * step - pre_bars
            ab = out_start + rel
            bb = b_in + rel
            if rel < 0:
                slots.append(("pre_a", ab, None, 1.0, 0.0))
            elif rel < ov:
                prog = rel / max(1.0, float(ov))
                # Standard bass-swap / filter EQ envelope: B's bass stays tucked until final bar/drop
                a_lo_g = 1.0 if prog < 0.75 else max(0.2, 1.0 - (prog - 0.75) * 3.2)
                b_lo_g = 0.15 if prog < 0.85 else 1.0
                slots.append(("blend", ab, bb, a_lo_g, b_lo_g))
            else:
                slots.append(("post_b", None, bb, 0.0, 1.0))
    else:
        a_pre = min(6, max(4, out_done - out_start))
        b_post = min(10, max(4, (b_land - b_in) + post_bars))
        for k in range(a_pre * subdiv):
            ab = (out_done - a_pre) + k * step
            # Include B's pre-cut vocal pickup on the very last slice before cut if b_pickup_ms < -60ms!
            is_last_slice = (k == a_pre * subdiv - 1) and (b_pickup_ms <= -60)
            bb = (float(b_in) + (b_pickup_ms / 1000.0) / max(0.25, fb.bar_sec)) if is_last_slice else None
            slots.append(("out_a", ab, bb, 1.0, 0.0 if is_last_slice else 0.0))
        for k in range(b_post * subdiv):
            bb = b_in + k * step
            phase = "runup_b" if bb < b_land - 1e-6 else "drop_b"
            slots.append((phase, None, bb, 0.0, 1.0))

    def _slice_stats(f: TrackFeatures, env: HighResEnvelope, deep: dict[str, Any], bp: Optional[float], low_eq: float):
        if bp is None or bp < 0.5 or bp > f.n_bars + 0.99:
            return None
        t0 = bar_pos_to_sec(f, bp)
        t1 = bar_pos_to_sec(f, bp + step)
        i0 = int(np.clip(round(t0 / env.dt), 0, len(env.low) - 1))
        i1 = int(np.clip(round(t1 / env.dt), i0 + 1, len(env.low)))
        lo_raw = float(env.low[i0:i1].mean())
        lo = int(round(lo_raw * low_eq * 100))
        mi = int(round(float(env.mid[i0:i1].mean()) * 100))
        hi = int(round(float(env.high[i0:i1].mean()) * 100))
        vo = int(round(float(env.vocal[i0:i1].mean()) * 100))
        lyr = _words_in_window(deep, t0, t1)
        return {"pos": fmt_bar_beat(bp), "bar_pos": round(bp, 3), "sec": round(t0, 2),
                "low": lo, "low_raw": int(round(lo_raw * 100)), "mid": mi, "high": hi,
                "vocal": vo, "lyrics": lyr}

    timeline: list[dict[str, Any]] = []
    collisions: list[dict[str, Any]] = []
    handoffs: list[dict[str, Any]] = []
    prev_a_lyr = ""
    ascii_rows = [
        "Phase   | Deck A (Outgoing Waveform + Lyrics)            | Deck B (Incoming Waveform + Lyrics)            | Interaction",
        "--------+------------------------------------------------+------------------------------------------------+------------------",
    ]

    shared_hooks = set((da.get("hook_words") or [])) & set((db_deep.get("hook_words") or []))

    for idx, (phase, ab, bb, a_eq, b_eq) in enumerate(slots):
        sa = _slice_stats(fa, env_a, da, ab, a_eq)
        sb = _slice_stats(fb, env_b, db_deep, bb, b_eq)
        a_sing = bool(sa and (sa["lyrics"] or sa["vocal"] >= 45))
        b_sing = bool(sb and (sb["lyrics"] or sb["vocal"] >= 45))

        tag = "solo_a" if sb is None else ("solo_b" if sa is None else "clean_blend")
        if sa and sb:
            if sa["lyrics"] and sb["lyrics"]:
                tag = "lyric_collision"
                collisions.append({"a_pos": sa["pos"], "b_pos": sb["pos"],
                                   "a_lyrics": sa["lyrics"], "b_lyrics": sb["lyrics"]})
            elif a_sing and b_sing:
                tag = "vocal_overlap"
                collisions.append({"a_pos": sa["pos"], "b_pos": sb["pos"],
                                   "a_lyrics": sa["lyrics"] or "(vocal)", "b_lyrics": sb["lyrics"] or "(vocal)"})
            elif sa["low_raw"] >= 55 and sb["low_raw"] >= 55 and b_eq > 0.5:
                tag = "bass_clash"
            elif not a_sing and sb["lyrics"]:
                tag = "pocket_vocal_in"
        if prev_a_lyr and not (sa and sa["lyrics"]) and sb and sb["lyrics"]:
            tag = "call_and_response"
            handoffs.append({"from_a_lyrics": prev_a_lyr, "to_b_lyrics": sb["lyrics"], "at_b_pos": sb["pos"]})
        if sb and abs(sb["bar_pos"] - b_land) < 1e-3:
            tag = "DROP_IMPACT" if tag not in ("lyric_collision", "call_and_response") else f"{tag}+DROP"

        prev_a_lyr = sa["lyrics"] if (sa and sa["lyrics"]) else (prev_a_lyr if phase == "out_a" and idx == len(slots) - 1 else "")

        def _fmt_side(st: Optional[dict[str, Any]]) -> str:
            if not st:
                return f"{'·':^46}"
            lyr_s = f' "{st["lyrics"][:21]}"' if st["lyrics"] else ""
            base = f"{st['pos']:>5} L{st['low']:02d}/M{st['mid']:02d}/V{st['vocal']:02d}{lyr_s}"
            return f"{base:<46}"[:46]

        ascii_rows.append(f"{phase:<7} | {_fmt_side(sa)} | {_fmt_side(sb)} | {tag}")
        timeline.append({"step": idx + 1, "phase": phase, "a": sa, "b": sb, "interaction": tag})

    # Explore nearby bar & sub-bar word-pocket shifts to surface alternate discovery hypotheses
    alternatives: list[dict[str, Any]] = []
    if explore_shifts:
        alternatives = _explore_transition_shifts(fa, fb, env_a, env_b, out_done, b_in, b_land, fam, ov)

    return {
        "a": {"id": fa.id, "title": fa.title, "bpm": fa.bpm, "camelot": fa.camelot,
              "lyric_source": da.get("lyric_source")},
        "b": {"id": fb.id, "title": fb.title, "bpm": fb.bpm, "camelot": fb.camelot,
              "lyric_source": db_deep.get("lyric_source")},
        "transition": {
            "family": fam, "technique": tech, "overlap_bars": ov,
            "a_out_start": out_start, "a_out_done": out_done,
            "b_in": b_in, "b_land": b_land, "b_pickup_ms": b_pickup_ms,
        },
        "summary": {
            "collision_slices": len(collisions),
            "collisions": collisions[:6],
            "call_and_response": handoffs[:4],
            "shared_hook_words": sorted(shared_hooks),
        },
        "alternatives": alternatives,
        "timeline": timeline,
        "ascii_overlay": "\n".join(ascii_rows[:120]),
    }


def _explore_transition_shifts(fa: TrackFeatures, fb: TrackFeatures, env_a: HighResEnvelope, env_b: HighResEnvelope,
                               out_done: int, b_in: int, b_land: int, fam: str, ov: int) -> list[dict[str, Any]]:
    """Evaluate nearby bar shifts & sub-bar word boundaries to surface cleaner or punchier options."""
    da, db_deep = fa.deep or {}, fb.deep or {}
    cands: list[dict[str, Any]] = []

    def _blend_clash_sec(e_bar: int, l_bar: int, span: int) -> tuple[float, str, str]:
        clash_s = 0.0
        ex_a, ex_b = "", ""
        for k in range(span):
            ba = e_bar - span + k
            bb = l_bar - span + k
            if ba < 1 or ba > fa.n_bars or bb < 1 or bb > fb.n_bars:
                continue
            ta0, ta1 = bar_pos_to_sec(fa, float(ba)), bar_pos_to_sec(fa, float(ba + 1))
            tb0, tb1 = bar_pos_to_sec(fb, float(bb)), bar_pos_to_sec(fb, float(bb + 1))
            la = _words_in_window(da, ta0, ta1)
            lb = _words_in_window(db_deep, tb0, tb1)
            va = fa.row(ba)[ROW_VOCAL] or 0
            vb = fb.row(bb)[ROW_VOCAL] or 0
            if (la or va >= 45) and (lb or vb >= 45):
                clash_s += fa.bar_sec
                if not ex_a and la:
                    ex_a = la
                if not ex_b and lb:
                    ex_b = lb
        return round(clash_s, 2), ex_a, ex_b

    if fam == "blend" and ov > 0:
        cur_clash, _, _ = _blend_clash_sec(out_done, b_land, ov)
        for delta_a in (-8, -4, 4, 8):
            cand_e = out_done + delta_a
            if cand_e - ov < 1 or cand_e >= fa.n_bars:
                continue
            cl, _, _ = _blend_clash_sec(cand_e, b_land, ov)
            mid_sent = cand_e in set(da.get("lyrics_mid_sentence") or [])
            if cl < cur_clash - 0.5 and not mid_sent:
                last_a = _words_in_window(da, bar_pos_to_sec(fa, float(cand_e - 2)), bar_pos_to_sec(fa, float(cand_e)))
                cands.append({
                    "kind": "shift_a_exit",
                    "a_out_done": cand_e, "b_in": b_land - ov, "b_land": b_land,
                    "vocal_clash_sec": cl,
                    "why": (f"Shifting Deck A exit {delta_a:+d} bars to bar {cand_e} cuts vocal overlap from "
                            f"{cur_clash:.1f}s -> {cl:.1f}s"
                            + (f' (finishing after "{last_a[:36]}")' if last_a else "")),
                })

    # Check pre-drop vocal hook pocket on Deck B if currently cutting straight onto b_land (or vice versa)
    b_pre_lyr = _words_in_window(db_deep, bar_pos_to_sec(fb, float(max(1, b_land - 2))), bar_pos_to_sec(fb, float(b_land)))
    if b_in == b_land and b_land > 2 and (b_pre_lyr or fb.is_pre_drop_callout(b_land)[0]):
        pre_s = max(1, b_land - (2 if len(b_pre_lyr.split()) >= 4 else 1))
        cands.append({
            "kind": "include_b_pre_drop_vocal",
            "a_out_done": out_done, "b_in": pre_s, "b_land": b_land,
            "why": (f"Deck B has a pre-drop callout in bars {pre_s}..{b_land - 1}"
                    + (f' ("{b_pre_lyr[:44]}")' if b_pre_lyr else "")
                    + f"; entering at bar {pre_s} lets that vocal hook set up the bar {b_land} drop."),
        })

    # Check sub-bar punchline cut pockets on Deck A within +/- 4 bars of out_done
    for p in (da.get("word_cut_pockets") or []):
        if abs(float(p["bar_pos"]) - float(out_done)) <= 4.0:
            b_open_lyr = _words_in_window(db_deep, bar_pos_to_sec(fb, float(b_in)) - 0.5, bar_pos_to_sec(fb, float(b_in + 2)))
            cands.append({
                "kind": "subbar_lyric_cut",
                "a_cut_bar_beat": p["bar_beat"],
                "a_cut_sec": p["sec"],
                "b_in": b_in, "b_land": b_land,
                "why": (f'Deck A finishes "{p["ending_phrase"]}" at bar {p["bar_beat"]} ({p["sec"]:.2f}s) '
                        f'followed by a {p["gap_after_sec"]:.2f}s vocal breath pocket'
                        + (f' -> hands cleanly into Deck B\'s "{b_open_lyr[:32]}"' if b_open_lyr else "")),
            })
            break

    return cands[:4]


def _tempo_comb_hypotheses(f: TrackFeatures) -> dict[str, Any]:
    """Compare Rekordbox's BPM against 150 fps percussive onset autocorrelation in 95..185 BPM."""
    if len(f.times) < 16 or f.micro is None or len(f.micro) != len(f.times):
        return {"rekordbox_bpm": f.bpm, "ambiguous": False, "hypotheses": []}
    dur = float(f.times[-1])
    if dur < 12.0:
        return {"rekordbox_bpm": f.bpm, "ambiguous": False, "hypotheses": []}
    fps = 50.0
    t_grid = np.arange(0.0, dur, 1.0 / fps)
    sig = np.interp(t_grid, f.times, 0.7 * f.micro[:, MIC_KICK] + 0.3 * f.micro[:, MIC_FLUX])
    sig = np.maximum(0.0, sig - np.convolve(sig, np.ones(15) / 15.0, mode="same"))
    if float(sig.std()) < 1e-5:
        return {"rekordbox_bpm": f.bpm, "ambiguous": False, "hypotheses": []}

    # Autocorrelation over lags corresponding to 95..185 BPM (quarter-note period)
    ac_scores: list[tuple[float, float]] = []
    for bpm_cand in np.arange(96.0, 184.5, 0.5):
        lag = int(round((60.0 / bpm_cand) * fps))
        if lag < 4 or lag * 4 >= len(sig):
            continue
        c1 = float(np.dot(sig[:-lag], sig[lag:]))
        c2 = float(np.dot(sig[:-2 * lag], sig[2 * lag:]))
        c4 = float(np.dot(sig[:-4 * lag], sig[4 * lag:]))
        norm = float(np.dot(sig, sig)) or 1.0
        ac_scores.append(((0.45 * c1 + 0.30 * c2 + 0.25 * c4) / norm, round(float(bpm_cand), 1)))

    if not ac_scores:
        return {"rekordbox_bpm": f.bpm, "ambiguous": False, "hypotheses": []}
    ac_scores.sort(reverse=True)
    best_sc, best_bpm = ac_scores[0]

    # Fold Rekordbox BPM into 96..184 for apples-to-apples comparison
    rb_folded = float(f.bpm)
    while rb_folded < 96.0:
        rb_folded *= 2.0
    while rb_folded > 184.0:
        rb_folded *= 0.5
    rb_sc = next((sc for sc, b in ac_scores if abs(b - rb_folded) <= 1.0), 0.0)

    # Check if a non-harmonic ratio (e.g. 3/2 triplet 100.98 vs 150, or 127 vs 150) beats Rekordbox's grid
    diff_pct = abs(best_bpm - rb_folded) / max(1.0, rb_folded) * 100.0
    ambiguous = bool((diff_pct >= 3.0 and best_sc > rb_sc * 1.15) or f.bpm >= 168.0 or f.bpm < 92.0)
    hyps = [{"bpm": round(f.bpm, 2), "onset_lock": round(rb_sc, 3), "kind": "rekordbox_grid"}]
    if diff_pct >= 2.5:
        ratio = round(best_bpm / max(1.0, f.bpm), 2)
        hyps.append({"bpm": best_bpm, "onset_lock": round(best_sc, 3),
                     "kind": "triplet_3_2_feel" if abs(ratio - 1.5) < 0.08 or abs(ratio - 0.67) < 0.06 else "onset_comb_peak"})
    if f.bpm >= 168.0:
        hyps.append({"bpm": round(f.bpm * 0.5, 2), "onset_lock": round(rb_sc, 3),
                     "kind": "half_time_feel" if f.groove_type == "half_time" else "half_tempo_mix_option"})
    return {"rekordbox_bpm": f.bpm, "ambiguous": ambiguous, "hypotheses": hyps}


def discover_track_triggers(f: TrackFeatures, lib: Any = None,
                            transcribe_anomalies: bool = False) -> dict[str, Any]:
    """Run non-dogmatic anomaly triggers & alternate discovery lenses on `f`."""
    triggers: list[dict[str, Any]] = []
    deep = f.deep or {}
    align = deep.get("lyric_alignment") or {}

    # 1) Competing Payoffs Lens: Drop 1 vs Drop 2, or Instrumental Drop vs Vocal Chorus
    drops = find_drops(f, top=5)
    if len(drops) >= 2:
        d0, d1 = drops[0], drops[1]
        close_scores = d1["score"] >= 0.78 * d0["score"]
        order_inverted = d0["bar"] > d1["bar"] + 16 and d1["score"] >= 0.70 * d0["score"]
        vocal_split = abs((d0["vocal"] or 0) - (d1["vocal"] or 0)) >= 35
        if close_scores or order_inverted or vocal_split:
            payoffs = []
            for d in sorted([d0, d1], key=lambda x: x["bar"]):
                b = int(d["bar"])
                pre_lyr = _words_in_window(deep, bar_pos_to_sec(f, float(max(1, b - 2))), bar_pos_to_sec(f, float(b)))
                drop_lyr = _words_in_window(deep, bar_pos_to_sec(f, float(b)), bar_pos_to_sec(f, float(min(f.n_bars, b + 8))))
                _, cam = f.key_at_bar(b)
                payoffs.append({
                    "bar": b, "time_sec": d["time"], "score": d["score"], "drop_type": d["drop_type"],
                    "kick_punch": d["kick_punch"], "riser_score": d["riser_score"], "camelot": cam,
                    "vocal_pct": d["vocal"], "bars_remaining_after": f.n_bars - b,
                    "pre_drop_lyrics": pre_lyr[:80], "drop_lyrics": drop_lyr[:100],
                })
            triggers.append({
                "trigger": "competing_payoffs",
                "question": (f"Multiple strong payoff moments exist (bar {payoffs[0]['bar']} vs bar {payoffs[1]['bar']}); "
                             f"inspect their vocal/drop roles rather than assuming loudest wins."),
                "candidates": payoffs,
            })

    # 2) Lyric <-> Waveform Divergence Lens (MV intros, dialogue skits, remix rearrangement)
    g_off = float(align.get("global_offset_sec") or 0.0)
    p_shifts = align.get("piecewise_shifts") or []
    unmatched = list(align.get("unmatched_vocal_windows") or [])
    if abs(g_off) >= 3.0 or p_shifts or unmatched:
        # Optional targeted Whisper transcription on unmatched vocal windows (e.g. MV dialogue skit!)
        if transcribe_anomalies and unmatched and is_local_audio(f.folder_path):
            for uw in unmatched[:2]:
                dur_u = max(2.0, min(30.0, float(uw["to_sec"] - uw["from_sec"])))
                tr = transcribe_lyrics_whisper(Path(f.folder_path), start_sec=float(uw["from_sec"]), duration_sec=dur_u)
                if tr and tr.get("lines"):
                    uw["whisper_transcript"] = " / ".join(ln["text"] for ln in tr["lines"])
        triggers.append({
            "trigger": "lyric_waveform_divergence",
            "question": "Studio lyrics and actual audio vocal activity (`PVDI`) diverge — check for MV intro/skit or remix edit.",
            "global_lyric_offset_sec": g_off,
            "lock_score": align.get("lock_score"),
            "piecewise_shifts": p_shifts,
            "unmatched_vocal_windows": unmatched,
        })

    # 3) Tempo & Beat-Phase Multi-Hypothesis Lens
    tempo_check = _tempo_comb_hypotheses(f)
    grid_check = check_grid(f)
    if tempo_check["ambiguous"] or grid_check["suspicious"] or grid_check.get("piecewise_offsets"):
        triggers.append({
            "trigger": "tempo_or_phase_ambiguity",
            "question": "Beat grid or tempo has competing rhythmic interpretations — compare kick & lyric downbeat lock.",
            "groove_type": f.groove_type,
            "tempo_hypotheses": tempo_check["hypotheses"],
            "grid_phase": {
                "suspicious": grid_check["suspicious"],
                "suggested_beat_offset": grid_check["suggested_beat_offset"],
                "piecewise_offsets": grid_check.get("piecewise_offsets") or [],
                "note": grid_check.get("note"),
            },
        })

    # 4) Sub-Bar Vocal Pickup & Punchline Cut Pockets Lens
    pickups = deep.get("lyric_pickups_ms") or {}
    pockets = deep.get("word_cut_pockets") or []
    strong_pickups = [{"bar": int(k), "offset_ms": v,
                       "lyrics": (deep.get("lyrics_by_bar") or {}).get(k, "")[:60]}
                      for k, v in pickups.items() if int(v) <= -80]
    if strong_pickups or pockets:
        triggers.append({
            "trigger": "subbar_vocal_pockets",
            "question": "Phrases start before downbeats or end cleanly mid-bar with breath space — prime for pre-beat cues or wordplay cuts.",
            "pre_bar_pickups": strong_pickups[:8],
            "word_cut_pockets": pockets[:8],
        })

    # 5) Neural DBN-Free Beatgrid Auditor (`Beat This!` / CPJKU)
    ml_beats = deep.get("ml_beats") or {}
    if ml_beats:
        sug_fix = int(ml_beats.get("suggested_grid_fix") or 0)
        p_conf = float(ml_beats.get("phase_confidence") or 0.0)
        pw_phase = ml_beats.get("piecewise_phase") or []
        skits = ml_beats.get("skit_windows") or []
        bpm_mis = bool(ml_beats.get("bpm_mismatch"))
        if (sug_fix != 0 and p_conf >= 0.58) or pw_phase or skits or bpm_mis:
            triggers.append({
                "trigger": "beat_this_grid_anomaly",
                "question": "Neural DBN-free beat tracker (`Beat This!`) disagrees with Rekordbox `PQTZ` — inspect for MV skit, beat-3/4 phase offset, or wrong BPM.",
                "neural_bpm": ml_beats.get("neural_bpm"),
                "rekordbox_bpm": ml_beats.get("rekordbox_bpm"),
                "suggested_grid_fix": sug_fix,
                "phase_confidence": p_conf,
                "piecewise_phase": pw_phase,
                "skit_windows": skits,
            })

    # 6) Neural EDM Structure & Human Cue Priors (`EDMFormer` + `MuQ` + `EDM-CUE` $r_8/r_{16}$)
    ml_struct = deep.get("ml_struct") or {}
    if ml_struct:
        dp = ml_struct.get("drop_priors") or []
        heur_drop = drops[0]["bar"] if drops else None
        if dp and heur_drop is not None and abs(int(dp[0]["bar"]) - int(heur_drop)) >= 4:
            triggers.append({
                "trigger": "neural_cue_prior_divergence",
                "question": (f"Neural structure/human-cue prior prefers drop bar {dp[0]['bar']} "
                             f"(score {dp[0]['score']}) over ANLZ heuristic bar {heur_drop}."),
                "neural_drop_priors": dp[:4],
                "neural_out_priors": (ml_struct.get("cue_out_priors") or [])[:4],
                "top_vibes": ml_struct.get("top_vibes") or [],
            })

    return {
        "track": {"id": f.id, "title": f.title, "artist": f.artist, "bpm": f.bpm,
                  "camelot": f.camelot, "groove": f.groove_type, "bars": f.n_bars},
        "trigger_count": len(triggers),
        "triggers": triggers,
    }
