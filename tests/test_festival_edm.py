"""Tests for the Festival Big-Room EDM upgrades:
150 fps micro-rhythm & groove feel, directional tension/emotion curves, vocal pickup protection,
Tier-2 local audio chroma/sub-bass + synced lyrics + wordplay, tension-transfer planner archetypes
(Drop-Swap, Anthem Entry, Solo Spotlight guard, Vocal Warble guard), wave/anti-whipsaw optimizer,
ledger-safe ActiveLoop=1 safety loops & A-D hot cue pads, stacked waveform runsheets, and WAV previews.
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

import synth
from rekordbox_mcp.engine import audio as A
from rekordbox_mcp.engine import features as F
from rekordbox_mcp.engine import optimizer as O
from rekordbox_mcp.engine import planner as P
from rekordbox_mcp.engine import profiles, runsheet


def _make_edm_track(track_id: str, bpm: float, *, groove: str = "four_on_floor", vocal_drop: bool = False,
                    with_pickup: bool = False, mid_phase_flip: bool = False, key: str = "Am",
                    camelot: str = "8A", title: str | None = None, artist: str = "DJ Synth", seed: int = 1) -> F.TrackFeatures:
    """Build realistic 150 fps festival EDM track with punchy kicks, rising snare builds, and a 1-bar pre-drop break."""
    rng = np.random.default_rng(seed)
    beat_s = 60.0 / bpm
    # Structure: 16 intro_groove -> 16 breakdown_emotion -> 7 riser_build -> 1 pre_drop_hook -> 16 bigroom drop -> 8 riser -> 16 drop 2 -> 16 outro
    sections = [
        ("Intro 1", 16, 0.32, 0.25, 0.35, 0.0, True, False),
        ("Down", 16, 0.06, 0.58, 0.42, 0.75, False, False),
        ("Up 2", 7, 0.08, 0.65, 0.80, 0.0, False, True),
        ("Break", 1, 0.01, 0.15, 0.20, 0.85 if with_pickup else 0.0, False, False),
        ("Chorus 1", 16, 0.98, 0.85, 0.82, 0.85 if vocal_drop else 0.0, True, False),
        ("Up 3", 8, 0.10, 0.62, 0.88, 0.0, False, True),
        ("Chorus 2", 16, 1.00, 0.88, 0.86, 0.85 if vocal_drop else 0.0, True, False),
        ("Outro 1", 16, 0.38, 0.25, 0.30, 0.0, True, False),
    ]
    n_bars = sum(s[1] for s in sections)
    n_beats = n_bars * 4 + 8
    times = 0.08 + beat_s * np.arange(n_beats)
    beats = (np.arange(n_beats) % 4) + 1
    length = float(times[-1] + beat_s)
    frames = int(length * F.WAVE_FPS) + 16
    wv = np.zeros((frames, 3), float)
    vfps = 22050 / 1024
    voc = np.zeros(int(length * vfps) + 8, np.uint8)

    phrases = []
    bar_no = 1
    for name, bars, lo, mi, hi, vo, has_kick, is_riser in sections:
        # Simulate a 2-beat fakeout shifting bars from bar 41 onward onto beat 3 when requested
        shift_beats = 2 if (mid_phase_flip and bar_no >= 41) else 0
        t0 = times[(bar_no - 1) * 4] + shift_beats * beat_s
        t1 = t0 + bars * 4 * beat_s
        f0, f1 = int(t0 * F.WAVE_FPS), min(frames, int(t1 * F.WAVE_FPS))
        if f1 > f0:
            u = np.linspace(0.0, 1.0, f1 - f0)
            if is_riser:
                wv[f0:f1, 0] = lo * 180
                wv[f0:f1, 1] = (0.35 + 0.55 * u) * 200
                wv[f0:f1, 2] = (0.30 + 0.68 * u) * 220
                # Accelerating snare roll flux across the riser
                roll_hz = 2.0 + 10.0 * (u ** 2)
                roll = 0.5 + 0.5 * np.sin(2 * np.pi * np.cumsum(roll_hz) / F.WAVE_FPS)
                wv[f0:f1, 1] *= 0.65 + 0.35 * roll
                wv[f0:f1, 2] *= 0.55 + 0.45 * roll
            else:
                wv[f0:f1] = np.array([lo * 155, mi * 190, hi * 190]) + rng.normal(0, 3, (f1 - f0, 3))
        if has_kick:
            for kb in range((bar_no - 1) * 4, (bar_no - 1 + bars) * 4):
                if kb >= len(times):
                    break
                bpos = (kb % 4) + 1
                fk = int(round((times[kb] + shift_beats * beat_s) * F.WAVE_FPS))
                if groove == "four_on_floor":
                    wv[max(0, fk):min(frames, fk + 5), 0] = 250.0
                elif groove == "half_time":
                    if bpos == 1:
                        wv[max(0, fk):min(frames, fk + 6), 0] = 252.0
                    elif bpos == 3:
                        wv[max(0, fk):min(frames, fk + 5), 1:] = 248.0
        va, vb = int(t0 * vfps), min(len(voc), int(t1 * vfps))
        if vo >= 0.5 and vb > va:
            voc[va:vb] = 4
        phrases.append({"name": name, "start": float(bar_no), "bars": bars,
                        "fill_at_beat": (bar_no + bars - 1) * 4 if is_riser else None})
        bar_no += bars

    if with_pickup:
        # Place a dry vocal pickup starting 260 ms before bar 17 (breakdown vocal hook) after quiet bar 16
        t_b17 = times[16 * 4]
        wv[int((t_b17 - 1.2) * F.WAVE_FPS):int(t_b17 * F.WAVE_FPS)] = 5.0
        voc[int((t_b17 - 1.2) * vfps):int((t_b17 - 0.30) * vfps)] = 0
        voc[int((t_b17 - 0.26) * vfps):int((t_b17 + 1.5) * vfps)] = 4

    wv_u8 = np.clip(wv, 0, 255).astype(np.uint8)
    return F.compute(track_id, bpm, times, beats, wv_u8, voc, vfps, length, phrases,
                     title=title or f"Festival {track_id}", artist=artist, key=key, camelot=camelot,
                     mood="high", bank="vivid")


def test_micro_rhythm_groove_and_edm_anatomy():
    f4 = _make_edm_track("h1", 128.0, groove="four_on_floor", with_pickup=True)
    fh = _make_edm_track("t1", 148.0, groove="half_time")
    assert f4.groove_type == "four_on_floor"
    assert fh.groove_type == "half_time"
    # Riser before Drop 1 (bar 41) has strong riser tension and pre-drop callout at bar 40
    assert f4.riser_score(41, 8) >= 0.55
    callout, c_bars = f4.is_pre_drop_callout(41)
    assert callout and c_bars in (1, 2)
    # Drop 1 (bars 41..56) has much higher kick punch than the breakdown (bars 17..32)
    assert f4.kick_win(41, 49) > f4.kick_win(17, 25) + 0.35
    # Vocal pickup before bar 17 is caught with a negative millisecond lead so the word isn't clipped
    assert f4.pickup_offset_ms(17) <= -150
    # Mid-chorus protection flags bar 45 (4 bars into a 16-bar drop)
    assert f4.is_mid_chorus(45)


def test_mid_track_piecewise_phase_detection():
    f = _make_edm_track("flip", 148.0, mid_phase_flip=True)
    g = F.check_grid(f)
    assert g["piecewise_offsets"] and g["piecewise_offsets"][0]["beat_offset"] == -2
    assert f.local_beat_offset(65) == -2


def test_festival_edm_planner_drop_swap_solo_guard_and_vocal_warble():
    fest = profiles.load("festival_edm")
    a = _make_edm_track("a", 128.0, title="Girls Anthem", artist="Alpha")
    b = _make_edm_track("b", 138.0, title="Girls Reloaded", artist="Beta")  # +10 BPM -> Drop-Swap or Anthem cut
    c = _make_edm_track("c", 139.0, vocal_drop=True, title="Skyline", artist="Gamma")
    d = _make_edm_track("d", 144.5, vocal_drop=True, title="Horizon", artist="Delta")  # 3.96% gap: >2.8% vocal limit!

    p = P.plan([a, b, c, d], P.PlanInputs(order=["a", "b", "c", "d"]), fest)
    txs = p["transitions"]
    # Every non-closer track gets >= min_solo_sec (32s) of spotlight time
    assert all(tx["solo_sec"] >= 30 for tx in txs)
    # c -> d has ~4.0% tempo gap with sustained vocals -> must NOT blend (prevents vocal warble)
    assert txs[2]["family"] == "cut"
    # Never repeats the same technique back-to-back
    techs = [r["technique"] for r in txs]
    assert all(x != y for x, y in zip(techs, techs[1:]))


def test_festival_dp_exact_cost_and_anti_whipsaw_order():
    fest = profiles.load("festival_edm")
    bpms = [126, 146, 128, 148, 130, 150]  # Deliberately whipsawing start order!
    fs = [_make_edm_track(f"w{i}", float(b), title=f"Banger {i}", artist=f"Artist {i}", seed=i)
          for i, b in enumerate(bpms)]
    whipsaw_order = [f.id for f in fs]
    opt = O.optimize_order(fs, fest, start=whipsaw_order, iters=3500, seed=3)
    assert opt["cost"] < O.order_cost(fs, whipsaw_order, fest)

    # Verify exact DP points optimizer matches planner.plan_cost on festival_edm (including decoupled sB!)
    ord_fs = [next(f for f in fs if f.id == tid) for tid in opt["order"]]
    inp = P.PlanInputs(order=opt["order"])
    pts = O.optimize_points(ord_fs, inp, fest)
    final = P.PlanInputs(order=opt["order"], landings=pts["landings"], entry_pins=pts["entries"],
                         exit_pins=pts["exits"], pair_pins={k: {"family": v} for k, v in pts["families"].items()})
    planned = P.plan(ord_fs, final, fest)
    assert abs(P.plan_cost(ord_fs, planned, fest) - pts["cost"]) < 1e-6


def test_tier2_local_audio_chroma_lyrics_wordplay_and_preview(tmp_path: Path, store):
    sr = A.PREVIEW_SR
    f_am = _make_edm_track("loc1", 128.0, title="Broadway Girls", artist="Alpha")
    f_cm = _make_edm_track("loc2", 130.0, key="C", camelot="8B", title="Girls Will Be Girls", artist="Beta")

    # Synthesise a real local .wav in A minor (55 Hz sub + 220/261.63/329.63 Hz triad)
    dur = f_am.length
    t = np.arange(int(dur * sr), dtype=np.float32) / sr
    sig = 0.45 * np.sin(2 * np.pi * 55.0 * t) + 0.25 * (
        np.sin(2 * np.pi * 220.0 * t) + np.sin(2 * np.pi * 261.63 * t) + np.sin(2 * np.pi * 329.63 * t)
    )
    wav_path = tmp_path / "loc1.wav"
    A._write_wav_16(wav_path, sig, sr)
    # Write a sidecar .lrc with a pre-bar vocal pickup before bar 17 and a multi-bar line spanning bar 18
    t_b17 = f_am.time_at(17)
    lrc_text = f"[00:{t_b17 - 0.35:05.2f}] Candy pink girls on the floor tonight\n[00:{t_b17 + 4.5:05.2f}] Drop it low\n"
    wav_path.with_suffix(".lrc").write_text(lrc_text, encoding="utf-8")
    f_am.folder_path = str(wav_path)

    deep = A.deep_analyze_track(f_am, store=store, fetch_lyrics=False)
    assert deep["has_local_audio"] is True and deep["has_synced_lyrics"] is True
    assert deep["overall_key"] == "Am" and deep["overall_camelot"] == "8A"
    assert 52.0 <= (deep["sub_hz"] or 0) <= 58.0
    assert 18 in deep["lyrics_mid_sentence"]
    assert int(deep["lyric_pickups_ms"]["17"]) <= -300

    # Wordplay matcher spots shared "girls" hook word
    wp = A.find_wordplay_pairs([f_am, f_cm])
    assert "girls" in wp[("loc1", "loc2")]

    # Preview renderer works in hybrid/local mode AND pure sonified ANLZ streaming mode
    fest = profiles.load("festival_edm")
    plan = P.plan([f_am, f_cm], P.PlanInputs(order=["loc1", "loc2"]), fest)
    prev1 = A.render_transition_preview(f_am, f_cm, plan["transitions"][0], tmp_path / "p_hybrid.wav")
    assert prev1["mode"] == "hybrid_audio_anlz" and prev1["duration_sec"] > 5.0
    with wave.open(prev1["path"], "rb") as wf:
        assert wf.getframerate() == sr and wf.getnframes() > sr * 5

    f_am.folder_path = "soundcloud:tracks:999"
    prev2 = A.render_transition_preview(f_am, f_cm, plan["transitions"][0], tmp_path / "p_stream.wav")
    assert prev2["mode"] == "sonified_anlz" and Path(prev2["path"]).stat().st_size > 20_000

    # Runsheet renders stacked 3-band SVG waveforms and beginner deck-steps
    pid = store.save_plan(playlist_id=None, name="Festival Test", profile="festival_edm",
                          params={}, summary=plan["summary"], tracks=plan["tracks"], cues=plan["cues"])
    html_out = runsheet.render(store.plan(pid),
                               times={x.id: [float(x.times[j]) for j in x.db] for x in (f_am, f_cm)},
                               features={"loc1": f_am, "loc2": f_cm})
    assert 'class="wf"' in html_out and 'class="steps-box"' in html_out


def test_active_safety_loops_and_ledger_safe_abcd_pads(live_engine, tmp_path: Path):
    """Verify ActiveLoop=1 safety loops & A-D hot cue pads on the real rekordbox DB copy."""
    from test_library_copy import _hot_cues, _playlist
    e = live_engine
    pl = _playlist(e)
    ids = e.playlist_ids(pl)[:5]

    # Put a hand-set hot cue in slot A on the first track to prove slot-collision shifting to E..P!
    e.lib.set_cue(ids[0], slot="A", bar=2, color="blue", comment="MY HAND PAD A")
    hand_before = _hot_cues(e, ids)
    assert any(t == ids[0] and slot == "A" for t, _, slot, _ in hand_before)

    p = e.plan_set(order=ids, playlist_id=pl, profile="festival_edm", use_model=False)
    r = e.apply_plan(p["plan_id"], dry_run=False, safety_loops=True, pad_mode="abcd")
    assert r["ok"] and r["verify"]["add"] == 0 and r["verify"]["delete"] == 0

    # Every hand-set hot cue from before is 100% untouched!
    after_all_hot = _hot_cues(e, ids)
    assert hand_before.issubset(after_all_hot)

    # Track 0 has an ActiveLoop=1 orange memory safety loop AND shifted its MIX IN pad out of occupied slot A into E..P!
    c0_cues = e.lib.cues(e.lib.content(ids[0]))
    active_loops = [q for q in c0_cues if q["type"] == "memory" and q["active_loop"] and q["loop_end_sec"]]
    assert len(active_loops) == 1 and active_loops[0]["color"] == "orange"
    mix_in_pads = [q for q in c0_cues if q["type"] == "hot" and (q["comment"] or "").startswith("MIX IN")]
    assert len(mix_in_pads) == 1 and mix_in_pads[0]["slot"] in "EFGHIJKLMNOP"

    # Idempotency: re-applying with same deck aids makes zero DB writes
    again = e.apply_plan(p["plan_id"], dry_run=False, safety_loops=True, pad_mode="abcd")
    assert again["added"] == 0 and again["deleted"] == 0 and again["backup"] is None

    # Turning deck aids off cleanly removes ONLY ledger-owned pads & safety loops, preserving hand-set cues
    off = e.apply_plan(p["plan_id"], dry_run=False, safety_loops=False, pad_mode="none")
    assert off["ok"] and _hot_cues(e, ids) == hand_before

    # Preview endpoint works end-to-end on real library tracks
    prev = e.preview_transition(p["plan_id"], 1, path=str(tmp_path / "real_tx1.wav"))
    assert Path(prev["path"]).exists() and prev["duration_sec"] > 4.0
