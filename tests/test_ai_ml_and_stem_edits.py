"""Tests for the 2025-2026 AI & Stem-Cut Playlist Upgrades:
* `D:/dj-setbox` / `RBMCP_MEDIA_DIR` storage isolation (`paths.py`)
* `Beat This!` DBN-free beatgrid auditor (`ml.compare_beats_to_rekordbox`) catching beat-4 (`-1`),
  beat-3 (`-2`), mid-song phase flips, and MV dialogue skits
* `EDMFormer` + `MuQ` structural priors, vocal-hook closure, and planner/DP exact cost invariance
* Korean Hangul romanization (`MMS_FA` forced alignment prep), ARPAbet phonetic rhyme wordplay, and
  4-stem harmonic/percussive mashability (`COCOLA`-style scoring)
* Signalsmith Stretch (`python-stretch`) + Spotify `pedalboard` 44.1 kHz stereo previews
* Option C Stem-Cut Playlist Builder (`Option A` clean-intro `.flac` + `Option B` 2-in-1 bridge `.flac`
  + multi-segment `<TEMPO>` and A-E Hot Cue XML export)
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from test_festival_edm import _make_edm_track
from rekordbox_mcp import paths
from rekordbox_mcp.engine import audio as A
from rekordbox_mcp.engine import edits as E
from rekordbox_mcp.engine import ml as ML
from rekordbox_mcp.engine import optimizer as O
from rekordbox_mcp.engine import overlay as OV
from rekordbox_mcp.engine import planner as P
from rekordbox_mcp.engine import profiles
from rekordbox_mcp.engine import stems as S


def test_media_root_and_ml_env_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    custom = tmp_path / "ext_drive_setbox"
    monkeypatch.setenv("RBMCP_MEDIA_DIR", str(custom))
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("TORCH_HOME", raising=False)
    monkeypatch.delenv("AUDIO_SEPARATOR_MODEL_DIR", raising=False)

    env_map = paths.configure_ml_env()
    assert paths.media_root() == custom
    assert Path(env_map["HF_HOME"]).is_dir()
    assert Path(env_map["TORCH_HOME"]).is_dir()
    assert Path(env_map["AUDIO_SEPARATOR_MODEL_DIR"]).is_dir()
    assert str(custom) in env_map["HF_HOME"]


def test_beat_this_auditor_catches_tremor_offset_and_mv_skits():
    f = _make_edm_track("tremor_like", 128.0)
    # Simulate real music starting after a 6.0s MV intro skit AND landing on Rekordbox beat 4 (-1 beat offset)!
    rb_times = f.times.astype(float)
    real_beats = rb_times[rb_times >= 6.0]
    # Pick Rekordbox indices where f.beats == 4 as the true musical downbeats!
    beat4_mask = (f.beats == 4) & (rb_times >= 6.0)
    real_downbeats = rb_times[beat4_mask]

    audit = ML.compare_beats_to_rekordbox(f, real_beats, real_downbeats)
    assert audit["suggested_grid_fix"] == -1
    assert audit["phase_confidence"] >= 0.90
    assert any(s["kind"] == "intro_skit_or_ambient" for s in audit["skit_windows"])

    # Attach to `f.deep` and verify `local_beat_offset` & `discover_track_triggers` surface it!
    f.deep = {"ml_beats": audit}
    assert f.local_beat_offset(33) == -1
    trig = OV.discover_track_triggers(f)
    names = {t["trigger"] for t in trig["triggers"]}
    assert "beat_this_grid_anomaly" in names


def test_neural_priors_chorus_guard_and_dp_cost_equivalence():
    fest = profiles.load("festival_edm")
    a = _make_edm_track("na", 128.0, vocal_drop=True, title="Neon Sky", artist="Alpha")
    b = _make_edm_track("nb", 130.0, vocal_drop=False, title="Starlight", artist="Beta")
    c = _make_edm_track("nc", 132.0, vocal_drop=True, title="Supernova", artist="Gamma")

    for idx, tf in enumerate((a, b, c)):
        vec = np.zeros(16, dtype=float)
        vec[idx] = 0.8
        vec[4] = 0.6
        vec /= np.linalg.norm(vec)
        muq_mock = {
            "bar_novelty": np.linspace(0.1, 0.9, tf.n_bars).tolist(),
            "top_vibes": [{"vibe": "festival big room", "score": 0.82}],
            "track_embed": vec.tolist(),
            "intro_embed": vec.tolist(),
            "drop_embed": vec.tolist(),
            "outro_embed": vec.tolist(),
        }
        priors = ML.build_neural_structure_priors(tf, edmformer_segs=None, muq_info=muq_mock)
        tf.deep = {"ml_struct": priors}

    # Verify DP points optimizer and planner.plan_cost stay 100% identical with neural priors active!
    fs = [a, b, c]
    inp = P.PlanInputs(order=["na", "nb", "nc"])
    pts = O.optimize_points(fs, inp, fest)
    final = P.PlanInputs(
        order=["na", "nb", "nc"], landings=pts["landings"], entry_pins=pts["entries"],
        exit_pins=pts["exits"], pair_pins={k: {"family": v} for k, v in pts["families"].items()},
    )
    planned = P.plan(fs, final, fest)
    assert abs(P.plan_cost(fs, planned, fest) - pts["cost"]) < 1e-6


def test_hangul_romanization_and_phonetic_wordplay():
    rom = S.romanize_for_mms("뱅뱅뱅 BANG tonight!")
    assert "baengbaengbaeng" in rom and "bang" in rom

    f1 = _make_edm_track("wp1", 128.0, title="Midnight Fire", artist="A")
    f2 = _make_edm_track("wp2", 130.0, title="Higher Desire", artist="B")
    f1.deep = {
        "hook_words": ["fire"],
        "word_cut_pockets": [{"bar_pos": 48.5, "ending_phrase": "set the night on fire"}],
        "lyric_lines": [{"start": 10.0, "end": 12.0, "text": "set the night on fire"}],
    }
    f2.deep = {
        "hook_words": ["higher", "desire"],
        "lyric_lines": [{"start": 1.0, "end": 3.0, "text": "take me higher into desire"}],
    }
    rich = A.find_wordplay_pairs_rich([f1, f2])
    pair = next((r for r in rich if r["a_id"] == "wp1" and r["b_id"] == "wp2"), None)
    assert pair is not None
    assert any("fire~" in r for r in pair["phonetic_rhymes"])


def test_signalsmith_pedalboard_dsp_and_option_c_stem_edits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RBMCP_MEDIA_DIR", str(tmp_path / "media"))
    sr = 44100
    fest = profiles.load("festival_edm")
    assert fest["deck_aids"]["safety_loops"] is False
    assert fest["deck_aids"]["pad_mode"] == "abcd"

    fa = _make_edm_track("ea", 128.0, vocal_drop=True, title="Your Man", artist="Josh Turner")
    fb = _make_edm_track("eb", 140.0, vocal_drop=False, title="All Of The Lights", artist="Kanye West")

    # Write stereo audio files + pre-populated 4-stem FLAC caches so Option A & Option B render fast without network
    for tf, freq in ((fa, 220.0), (fb, 261.63)):
        n = int(round(tf.length * sr))
        t = np.arange(n, dtype=np.float32) / sr
        voc = 0.25 * np.sin(2 * np.pi * freq * 2 * t)
        drm = 0.30 * (np.sin(2 * np.pi * 60.0 * t) * (np.mod(t, 60.0 / tf.bpm) < 0.08))
        bas = 0.30 * np.sin(2 * np.pi * (freq / 4.0) * t)
        oth = 0.20 * np.sin(2 * np.pi * freq * t)
        full = np.vstack([voc + drm + bas + oth, voc + drm + bas + oth]).astype(np.float32)
        track_file = tmp_path / f"{tf.id}.flac"
        written_track = S.write_audio_stereo(track_file, full, sr=sr)
        tf.folder_path = str(written_track)

        cdir = S.stem_cache_path(tf.id, written_track)
        cdir.mkdir(parents=True, exist_ok=True)
        for s_name, arr_1d in (("vocals", voc), ("drums", drm), ("bass", bas), ("other", oth)):
            S.write_audio_stereo(cdir / f"{s_name}.flac", np.vstack([arr_1d, arr_1d]), sr=sr)
        envs = S.compute_stem_envelopes(
            {k: np.vstack([v, v]) for k, v in (("vocals", voc), ("drums", drm), ("bass", bas), ("other", oth))},
            sr=sr,
        )
        np.savez_compressed(str(cdir / "envelopes_25hz.npz"), **envs)
        (cdir / "meta.json").write_text('{"quality": "pro", "sr": 44100, "version": 1}', encoding="utf-8")

    # 1) Verify COCOLA-style 4-stem mashability scorer runs on cached stems
    mash = ML.score_stem_mashability(fa, fb, 41, 49, 33, 41)
    assert mash["source"] == "stems_cocola_dsp"
    assert 0.0 <= mash["harmonic_coherence"] <= 1.0
    assert 0.0 <= mash["percussive_coherence"] <= 1.0

    # 2) Verify 44.1 kHz stereo Signalsmith + Pedalboard transition preview
    planned = P.plan([fa, fb], P.PlanInputs(order=["ea", "eb"]), fest)
    tx0 = planned["transitions"][0]
    hifi_prev = A.render_transition_preview(fa, fb, tx0, tmp_path / "hifi_tx.flac", hi_fi=True)
    assert hifi_prev["mode"] == "hifi_signalsmith_stereo"
    assert hifi_prev["sample_rate"] == 44100 and Path(hifi_prev["path"]).is_file()

    # 3) Verify Option A (`clean_intro`) strips clashing intro drums/bass before drop
    opt_a = E.render_option_a_clean_intro(fb, b_in_bar=33, b_land_bar=41, out_path=tmp_path / "opt_a.flac")
    assert Path(opt_a["path"]).is_file() and opt_a["kind"] == "option_a_clean_intro"

    # 4) Verify Option B (`bridge_mashup`) renders 2-in-1 bridge + multi-segment `<TEMPO>` + Pad D loop XML!
    opt_b = E.render_option_b_bridge(
        fa, fb, planned["tracks"][0], planned["tracks"][1], tx0,
        out_path=tmp_path / "opt_b_bridge.flac", bridge_style="wordplay_handoff",
    )
    assert Path(opt_b["path"]).is_file()
    assert len(opt_b["tempos"]) == 2  # 128 BPM -> 140 BPM multi-tempo grid!
    assert any(c["slot"] == "D" and c["type"] == "hot_loop" for c in opt_b["cues"])

    from rekordbox_mcp.engine.exporters import ExportCue, ExportSet, ExportTrack, EXPORTERS
    exp_track = ExportTrack(
        id="br1", title=opt_b["title"], artist=opt_b["artist"], bpm=opt_b["bpm"], key="Am",
        length_sec=opt_b["duration_sec"], location=opt_b["path"], first_beat_sec=0.08,
        cues=[ExportCue(c["sec"], c["color"], c["comment"], slot=c["slot"], end_sec=c["end_sec"], kind=c["type"])
              for c in opt_b["cues"]],
        tempos=opt_b["tempos"],
    )
    _, xml_data = EXPORTERS["rekordbox_xml"](ExportSet(name="Bridge XML Test", tracks=[exp_track]))
    root = ET.fromstring(xml_data.decode("utf-8"))
    tr_el = root.find("./COLLECTION/TRACK")
    assert tr_el is not None
    assert len(tr_el.findall("TEMPO")) == 2
    # Pad D safety loop has Type="4" and Num="3" (A=0, B=1, C=2, D=3)
    assert any(pm.attrib.get("Type") == "4" and pm.attrib.get("Num") == "3" for pm in tr_el.findall("POSITION_MARK"))


def test_wordplay_stutter_bridge_5x_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RBMCP_MEDIA_DIR", str(tmp_path / "media_wp"))
    sr = 44100
    fa = _make_edm_track("bway", 150.0, vocal_drop=True, title="Broadway Girls", artist="Lil Durk & Morgan Wallen")
    fb = _make_edm_track("gwbg", 130.0, vocal_drop=False, title="Girls Will Be Girls", artist="ITZY")

    for tf, freq in ((fa, 220.0), (fb, 277.18)):
        n = int(round(tf.length * sr))
        t = np.arange(n, dtype=np.float32) / sr
        voc = 0.28 * np.sin(2 * np.pi * freq * 2 * t)
        # Carve a clear pre-beat consonant onset on Track B 60ms before Beat 1 (`times[0]`)
        if tf.id == "gwbg" and len(tf.times):
            b1 = float(tf.times[0])
            quiet_end = max(0, int(round((b1 - 0.06) * sr)))
            if quiet_end > 0:
                voc[:quiet_end] = 0.0
        drm = 0.25 * (np.sin(2 * np.pi * 65.0 * t) * (np.mod(t, 60.0 / tf.bpm) < 0.07))
        bas = 0.22 * np.sin(2 * np.pi * (freq / 4.0) * t)
        oth = 0.18 * np.sin(2 * np.pi * freq * t)
        full = np.vstack([voc + drm + bas + oth, voc + drm + bas + oth]).astype(np.float32)
        written = S.write_audio_stereo(tmp_path / f"{tf.id}.flac", full, sr=sr)
        tf.folder_path = str(written)

        cdir = S.stem_cache_path(tf.id, written)
        cdir.mkdir(parents=True, exist_ok=True)
        for s_name, arr_1d in (("vocals", voc), ("drums", drm), ("bass", bas), ("other", oth)):
            S.write_audio_stereo(cdir / f"{s_name}.flac", np.vstack([arr_1d, arr_1d]), sr=sr)
        envs = S.compute_stem_envelopes(
            {k: np.vstack([v, v]) for k, v in (("vocals", voc), ("drums", drm), ("bass", bas), ("other", oth))},
            sr=sr,
        )
        np.savez_compressed(str(cdir / "envelopes_25hz.npz"), **envs)
        (cdir / "meta.json").write_text('{"quality": "pro", "sr": 44100, "version": 1}', encoding="utf-8")

    # Verify `_sculpt_word_grain` preserves exact sample budget while keeping head + coda consonants intact
    long_grain = np.ones((2, int(0.84 * sr)), dtype=np.float32) * 0.25
    sculpted = E._sculpt_word_grain(long_grain, sr=sr, target_dur_sec=0.4615)
    assert abs(sculpted.shape[1] - int(round(0.4615 * sr))) <= 1

    # Render 5x `'girls'` loop bridge locked to Track B's 130 BPM beat grid
    res = E.render_wordplay_stutter_bridge(
        fa, fb, out_path=tmp_path / "girls_5x_bridge.flac",
        loop_word="girls", loop_count=5, beat_subdiv=1.0,
        a_in_sec=20.0, a_out_done_sec=36.0, a_word_span_sec=(34.84, 35.68),
        b_beat1_sec=float(fb.times[0]), b_drop_sec=25.0, b_out_start_sec=40.0, b_out_done_sec=48.0,
    )
    assert Path(res["path"]).is_file()
    assert Path(res["rekordbox_xml"]).is_file()
    assert res["loop_count"] == 5
    expected_hook_sec = res["loop_starts_at_sec"] + 5 * (60.0 / 130.0)
    assert abs(res["b_hook_enters_at_sec"] - expected_hook_sec) <= 0.005

    # Verify all 5 stutter pulses have crisp non-silent energy and XML contains 2 `<TEMPO>` markers + Pad D loop
    audio_out, _ = S.decode_stereo(res["path"], target_sr=sr)
    mono = audio_out.mean(axis=0)
    beat_s = 60.0 / 130.0
    for k in range(5):
        i0 = int((res["loop_starts_at_sec"] + k * beat_s) * sr)
        i1 = int((res["loop_starts_at_sec"] + (k + 1) * beat_s) * sr)
        assert float(np.sqrt(np.mean(mono[i0:i1] ** 2))) > 0.03

    xml_root = ET.fromstring(Path(res["rekordbox_xml"]).read_text(encoding="utf-8"))
    tr_el = xml_root.find("./COLLECTION/TRACK")
    assert tr_el is not None
    assert len(tr_el.findall("TEMPO")) == 2
    assert any(pm.attrib.get("Type") == "4" and pm.attrib.get("Num") == "3" for pm in tr_el.findall("POSITION_MARK"))

    # Verify `board_first` router never emits 2-in-1 mashups, choosing `board_word_loop` instead!
    fest = profiles.load("festival_edm")
    dec = E.classify_transition_edit(
        fa, fb, {"family": "cut", "technique": "wordloop", "out_done": 49, "b_in": 1, "b_land": 17},
        fest, wordplay_pairs={("bway", "gwbg"): ["girls"]}, mode="board_first",
    )
    assert dec["action"] == "board_word_loop" and dec["loop_word"] == "girls"

    # Verify live controller simulator (`simulate_board_transition_wav`)
    sim = E.simulate_board_transition_wav(
        fa, fb, tmp_path / "sim_board.wav",
        mode="word_loop", loop_start_sec=34.84, loop_end_sec=35.30, loop_repeats=5, b_cue_sec=0.15,
    )
    assert Path(sim["path"]).is_file() and sim["mode"] == "word_loop"


def test_mcp_server_board_first_tools_and_mcp_app():
    import asyncio
    from rekordbox_mcp.server import mcp

    async def _check():
        tools = {t.name: t.to_mcp_tool() for t in await mcp.list_tools()}
        expected_model_tools = {
            "separate_track_stems",
            "snap_board_word_loop",
            "simulate_board_transition",
            "inspect_workbench_pair",
            "pin_workbench_transition",
            "build_board_pack",
            "discover_library_anchors",
            "open_workbench",
            "ml_status",
        }
        assert expected_model_tools.issubset(set(tools.keys()))

        # Verify Antigravity MCP App `_meta` on `open_workbench` + `visibility: ["app"]` on app-only RPC tools
        wb_meta = tools["open_workbench"].meta or {}
        assert wb_meta.get("ui", {}).get("resourceUri") == "ui://setbox/workbench.html"
        eps = wb_meta.get("com.google.antigravity/ui", {}).get("entrypoints", [])
        assert {e["type"] for e in eps} == {"aux_pane", "global"}
        assert tools["wb_app_pair"].meta["ui"]["visibility"] == ["app"]

        # Verify `ui://setbox/workbench.html` resource serves bundled self-contained MCP App HTML
        resources = {str(r.uri): r.to_mcp_resource() for r in await mcp.list_resources()}
        assert "ui://setbox/workbench.html" in resources
        assert resources["ui://setbox/workbench.html"].mime_type == "text/html;profile=mcp-app"
        res_content = await mcp.read_resource("ui://setbox/workbench.html")
        html_str = res_content.contents[0].content
        assert "__SETBOX_MCP__" in html_str and "Dual-Deck Board Workbench" in html_str

    asyncio.run(_check())


