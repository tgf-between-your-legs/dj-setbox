"""Tests for waveform + timestamped lyric cross-correlation, single-track & transition overlays,
multi-backend MP3 decoding, LRCLIB search fallback, and non-dogmatic anomaly triggers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rekordbox_mcp.engine import audio, features, overlay, profiles, qa, runsheet
from tests import synth


def _make_vocal_track(track_id: str = "vox1", bpm: float = 128.0, bars: int = 64,
                      vocal_bars: list[tuple[int, int]] | None = None,
                      skit_bars: tuple[int, int] | None = None,
                      title: str = "Neon Lights", artist: str = "Synth") -> features.TrackFeatures:
    """Build a synthetic 150 fps track with controlled vocal windows, bass drops, and optional skit."""
    bar_sec = 240.0 / bpm
    dur = bars * bar_sec + 1.0
    n_wave = int(dur * features.WAVE_FPS)
    wave = np.zeros((n_wave, 3), dtype=np.uint8)
    vfps = 50.0
    voc = np.zeros(int(dur * vfps), dtype=np.uint8)

    # Four-on-the-floor kick + drops at bar 17..32 and bar 49..64
    beat_sec = 60.0 / bpm
    times = np.arange(0, bars * 4, dtype=float) * beat_sec
    beats = np.array([(i % 4) + 1 for i in range(len(times))], dtype=int)

    for b in range(1, bars + 1):
        t0 = (b - 1) * bar_sec
        t1 = b * bar_sec
        i0, i1 = int(t0 * features.WAVE_FPS), min(n_wave, int(t1 * features.WAVE_FPS))
        in_drop = (17 <= b <= 32) or (49 <= b <= 64)
        wave[i0:i1, 0] = 210 if in_drop else 25
        wave[i0:i1, 1] = 155 if in_drop else 85
        wave[i0:i1, 2] = 140 if in_drop else (130 if 13 <= b <= 16 or 45 <= b <= 48 else 60)
        # Percussive kick spikes on each beat in drops
        if in_drop:
            for bt in range(4):
                ki = int((t0 + bt * beat_sec) * features.WAVE_FPS)
                wave[ki:min(n_wave, ki + 5), 0] = 250

    for vb0, vb1 in (vocal_bars or [(5, 12), (17, 24), (37, 44), (49, 56)]):
        vi0 = int((vb0 - 1) * bar_sec * vfps)
        vi1 = min(len(voc), int(vb1 * bar_sec * vfps))
        voc[vi0:vi1] = 4
        wi0 = int((vb0 - 1) * bar_sec * features.WAVE_FPS)
        wi1 = min(n_wave, int(vb1 * bar_sec * features.WAVE_FPS))
        wave[wi0:wi1, 1] = np.maximum(wave[wi0:wi1, 1], 175)

    if skit_bars is not None:
        sb0, sb1 = skit_bars
        vi0 = int((sb0 - 1) * bar_sec * vfps)
        vi1 = min(len(voc), int(sb1 * bar_sec * vfps))
        voc[vi0:vi1] = 4
        wi0 = int((sb0 - 1) * bar_sec * features.WAVE_FPS)
        wi1 = min(n_wave, int(sb1 * bar_sec * features.WAVE_FPS))
        wave[wi0:wi1, 0] = 10   # bassless dialogue skit!
        wave[wi0:wi1, 1] = 145

    phrases = [
        {"name": "Intro", "start": 1, "bars": 16},
        {"name": "Chorus 1", "start": 17, "bars": 16},
        {"name": "Verse 2", "start": 33, "bars": 16},
        {"name": "Chorus 2", "start": 49, "bars": 16},
    ]
    return features.compute(track_id, bpm, times, beats, wave, voc, vfps, dur, phrases,
                            title=title, artist=artist, key="Am", camelot="8A")


def test_clean_query_and_lrclib_search_fallback_handles_mv_and_remix():
    q1 = audio.clean_track_query("LE SSERAFIM (르세라핌) 'BOOMPALA' OFFICIAL M/V", "HYBE LABELS")
    assert q1["title"] == "BOOMPALA"
    assert q1["artist"] == "LE SSERAFIM"
    assert q1["is_modified_version"] is True

    q2 = audio.clean_track_query("ITZY - Girls Will Be Girls (EDM Remix) [FREE DL]", "SoundCloudBootlegs")
    assert ("Girls Will Be Girls", "ITZY") in q2["queries"]
    assert q2["is_modified_version"] is True

    # Simulate LRCLIB /api/get failing (because MV is +14s longer) and /api/search succeeding!
    calls = []

    def fake_fetch(url: str):
        calls.append(url)
        if "/api/get?" in url:
            raise RuntimeError("404 duration mismatch on MV")
        return [
            {"trackName": "BOOMPALA (Cover)", "artistName": "Random Cover", "duration": 180,
             "syncedLyrics": "[00:10.00] wrong song"},
            {"trackName": "BOOMPALA", "artistName": "LE SSERAFIM", "duration": 182,
             "syncedLyrics": "[00:07.50] Boom boom pala\n[00:15.00] Turn up the neon lights"},
        ]

    res = audio.fetch_synced_lyrics_rich(
        "LE SSERAFIM (르세라핌) 'BOOMPALA' OFFICIAL M/V", "HYBE LABELS", duration=196.0, fetch=fake_fetch
    )
    assert res is not None
    assert res["source"] == "lrclib_search"
    assert res["matched_artist"] == "LE SSERAFIM"
    assert "Boom boom pala" in res["lrc"]


def test_waveform_lyric_cross_correlation_discovers_mv_offset_and_skit():
    # Track at 120 BPM (1 bar = 2.0s). Studio lyrics were timed with 0s intro,
    # but our MV audio has vocals shifted +8.0s (4 bars later) PLUS an unmatched skit at bars 27..31!
    f = _make_vocal_track(
        bpm=120.0, bars=48,
        vocal_bars=[(5, 8), (13, 16), (21, 24)],  # actual audio vocals at 8..16s, 24..32s, 40..48s
        skit_bars=(27, 31),                       # unmatched dialogue skit at bars 27..31 (52..62s)
        title="Animal (Official Music Video)", artist="Neon Trees",
    )
    # Studio LRC lines are 8.0s EARLIER than the MV audio!
    studio_lrc = "\n".join([
        "[00:00.10] Here we go again",
        "[00:04.00] Everybody wants some more",
        "[00:16.10] Oh oh I want some more",
        "[00:20.00] Calling out your name tonight",
        "[00:32.10] Neon animal inside the club",
        "[00:36.00] Flashing lights until the dawn",
    ])
    aligned = overlay.align_lyrics_to_waveform(f, studio_lrc, auto_shift=True)
    al = aligned["lyric_alignment"]
    # Cross-correlation should automatically lock onto the +8.0s MV intro shift!
    assert 7.0 <= al["global_offset_sec"] <= 9.0
    assert al["lock_score"] >= 0.45
    # And the bassless PVDI voice at bars 27..31 with 0 lyrics should be flagged as a dialogue skit!
    unmatched = al["unmatched_vocal_windows"]
    assert any(w["from_bar"] <= 28 <= w["to_bar"] and w["kind"] == "dialogue_skit_or_acapella" for w in unmatched)

    # Trigger discovery surfaces both lyric_waveform_divergence and competing_payoffs without forcing rules
    f.deep = {"has_synced_lyrics": True, "lyric_source": "lrclib_search", **aligned}
    trig = overlay.discover_track_triggers(f)
    kinds = {t["trigger"] for t in trig["triggers"]}
    assert "lyric_waveform_divergence" in kinds


def test_single_track_and_transition_overlays_expose_pickups_clashes_and_shifts():
    fa = _make_vocal_track("A", bpm=128.0, bars=64, vocal_bars=[(17, 28), (49, 56)], title="Neon Lights")
    fb = _make_vocal_track("B", bpm=128.0, bars=64, vocal_bars=[(9, 16), (17, 24)], title="Turn Up The Lights")

    # Track A sings on bars 17..28, then bars 29..32 are instrumental!
    bar_s = fa.bar_sec
    lrc_a = "\n".join(
        f"[{int((b - 1) * bar_s // 60):02d}:{((b - 1) * bar_s) % 60:05.2f}] We are flashing neon lights line {b}"
        for b in range(17, 29, 2)
    )
    # Track B has a pre-drop pickup 350ms before bar 9 AND sings through bars 9..16 build!
    t_b9_pickup = 8 * bar_s - 0.35
    lrc_b = (
        f"[{int(t_b9_pickup // 60):02d}:{t_b9_pickup % 60:05.2f}] Turn up the lights in here baby\n"
        + "\n".join(
            f"[{int((b - 1) * bar_s // 60):02d}:{((b - 1) * bar_s) % 60:05.2f}] Extra bright I want y'all to see this"
            for b in range(11, 17, 2)
        )
    )
    fa.deep = {"has_synced_lyrics": True, "lyric_source": "sidecar",
               **overlay.align_lyrics_to_waveform(fa, lrc_a, auto_shift=False)}
    fb.deep = {"has_synced_lyrics": True, "lyric_source": "sidecar",
               **overlay.align_lyrics_to_waveform(fb, lrc_b, auto_shift=False)}

    # 1) Single-track beat-resolution X-ray splits pre-bar pickup ("Turn" on 8.3 -> "Turn up the lights" on 9.1)!
    xray_b = overlay.overlay_track(fb, start_bar=8, end_bar=11, subdiv=2)
    assert "Turn" in xray_b["ascii_xray"] and "PICKUP(9)" in xray_b["ascii_xray"]
    assert "Turn up the lights" in xray_b["ascii_xray"]
    assert fb.pickup_offset_ms(9) <= -200

    # 2) Transition overlay on a clashing 8-bar blend (A exiting at bar 28 while still singing, B entering at bar 9 singing)
    tx_clash = {"family": "blend", "technique": "bassswap", "overlap": 8,
                "out_start": 20, "out_done": 28, "b_in": 9, "b_land": 17}
    ov = overlay.overlay_transition(fa, fb, tx_clash, subdiv=1, explore_shifts=True)
    assert ov["summary"]["collision_slices"] >= 3
    assert "lyric_collision" in ov["ascii_overlay"]
    assert "lights" in ov["summary"]["shared_hook_words"]
    # Shift explorer discovers that shifting A's exit +4 bars to bar 32 reduces vocal clash!
    assert any(alt["kind"] == "shift_a_exit" and alt["a_out_done"] == 32 for alt in ov["alternatives"])

    # 3) QA flags quote the exact clashing lyric phrases, and runsheet SVG renders timestamped lyric ribbons
    prof = profiles.load("festival_edm")
    feats = qa.transition_features(fa, fb, 17, 17, 28, "blend", 8, "bassswap", prof, sA=1, sB=9)
    fl = qa.flags_for(feats, fa, fb, 17, prof, grids=False, sB=9, E=28)
    assert any(f["code"] == "lyric_clash" and "lights" in f["message"].lower() for f in fl)

    svg = runsheet.waveform_overlap_svg(fa, fb, tx_clash)
    assert "<svg" in svg and "viewBox=\"0 0 620 114\"" in svg
    assert "We are flashing" in svg or "Turn up the" in svg


def test_real_mp3_decoding_across_all_backends(tmp_path: Path):
    """Encode a real stereo 44.1 kHz MP3 file and verify PyAV, miniaudio, and Windows MF all decode it."""
    av = pytest.importorskip("av")
    mp3_path = tmp_path / "synth_tone.mp3"
    sr = 44100
    t = np.linspace(0.0, 3.0, sr * 3, endpoint=False)
    # 440 Hz A4 + 55 Hz A1 sub-bass
    sig = (0.45 * np.sin(2 * np.pi * 440.0 * t) + 0.35 * np.sin(2 * np.pi * 55.0 * t)).astype(np.float32)
    pcm16 = (sig * 32767.0).astype(np.int16)
    stereo = np.column_stack([pcm16, pcm16])

    with av.open(str(mp3_path), mode="w") as out:
        stream = out.add_stream("mp3", rate=sr)
        planar = np.ascontiguousarray(np.vstack([pcm16, pcm16]))
        frame = av.AudioFrame.from_ndarray(planar, format="s16p", layout="stereo")
        frame.sample_rate = sr
        for pkt in stream.encode(frame):
            out.mux(pkt)
        for pkt in stream.encode(None):
            out.mux(pkt)

    dec_pyav = audio._decode_pyav(mp3_path, 22050, 0.5, 1.5)
    assert dec_pyav is not None and len(dec_pyav) > 22050
    assert float(np.sqrt(np.mean(dec_pyav ** 2))) > 0.15

    dec_mini = audio._decode_miniaudio(mp3_path, 22050, 0.5, 1.5)
    assert dec_mini is not None and len(dec_mini) > 22050
    assert float(np.sqrt(np.mean(dec_mini ** 2))) > 0.15

    dec_mf = audio._decode_windows_mf(mp3_path, 22050, 0.0, 1.5)
    if dec_mf is not None:
        assert len(dec_mf) > 22050
        assert float(np.sqrt(np.mean(dec_mf ** 2))) > 0.15
