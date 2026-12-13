"""MCP tools for the set-planning engine (registered on the main rekordbox server).

Read/plan tools are safe while rekordbox is open. Tools that write to rekordbox
(apply_plan, stage_audition with dry_run=False) need rekordbox CLOSED and take one
PROTECTED backup per call.
"""
from __future__ import annotations

import base64
import io
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
from mcp.types import CallToolResult, TextContent

from ..rbcore import public
from .service import Engine

WORKBENCH_URI = "ui://setbox/workbench.html"
WORKBENCH_PANE_META = {
    "ui": {
        "resourceUri": WORKBENCH_URI,
        "visibility": ["model", "app"],
    },
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "Transition Workbench"},
            {"type": "global", "title": "DJ Setbox Workbench"},
        ]
    },
}
APP_ONLY_META = {"ui": {"visibility": ["app"]}}
MODEL_AND_APP_META = {"ui": {"visibility": ["model", "app"]}}

_engine: Optional[Engine] = None


def register(mcp, lib) -> None:
    def eng() -> Engine:
        global _engine
        if _engine is None:
            _engine = Engine(lib=lib)
        lib.reopen()
        return _engine

    # ---------------------------------------------------------------- phase 1: track memory + safe planner
    @mcp.tool
    def analyze_track(track_id: str, refresh: bool = False) -> dict[str, Any]:
        """Deep structural & emotional analysis of one track from rekordbox's 150 fps data: EDM sections (breakdowns, risers, pre-drop vocal hooks, drop subtypes), groove feel (4x4 vs half-time), arousal/valence/tension, drop & entry candidates, and grid precision."""
        return public(eng().analyze_track(track_id, refresh))

    @mcp.tool
    def deep_analyze(track_id: Optional[str] = None, playlist_id: Optional[str] = None,
                     fetch_lyrics: bool = True, transcribe_missing: bool = False,
                     run_ml: bool = True, separate_stems: bool = False,
                     stem_quality: str = "fast", refresh: bool = False) -> dict[str, Any]:
        """Tier-2/3 local audio + neural analysis for one track or a playlist: extracts chromagram keys, sub-bass Hz, `Beat This!` DBN-free beatgrid checks, `EDMFormer`+`MuQ` structural & human cue priors (`run_ml=True`), optional 4-stem separation + `MMS_FA` vocal-stem forced alignment (`separate_stems=True`), and exact + phonetic ARPAbet wordplay pairs."""
        return public(eng().deep_analyze(track_id=track_id, playlist_id=playlist_id,
                                         fetch_lyrics=None if fetch_lyrics else False, refresh=refresh,
                                         transcribe_missing=transcribe_missing, run_ml=run_ml,
                                         separate_stems=separate_stems, stem_quality=stem_quality))

    @mcp.tool
    def inspect_track_overlay(track_id: str, start_bar: int = 1, end_bar: Optional[int] = None,
                              subdiv: int = 1, transcribe: bool = False) -> dict[str, Any]:
        """Line up a track's 150 fps 3-band waveform (`PWV7`: low/mid/high), kick punch, and vocal curve (`PVDI`) directly with timestamped lyrics at bar (`subdiv=1`), half-bar (`subdiv=2`), or beat (`subdiv=4`) resolution. Reveals pre-drop vocal hooks, mid-sentence chop traps, MV skits, and sub-bar wordplay cut pockets (`transcribe=True` runs local Whisper word timestamps when lyrics are missing)."""
        return public(eng().inspect_track_overlay(track_id, start_bar=start_bar, end_bar=end_bar,
                                                  subdiv=subdiv, transcribe=transcribe))

    @mcp.tool
    def inspect_transition_overlay(a_id: Optional[str] = None, b_id: Optional[str] = None,
                                   plan_id: Optional[int] = None, pos: Optional[int] = None,
                                   profile: str = "festival_edm", a_cut_bar: Optional[int] = None,
                                   b_in_bar: Optional[int] = None, b_land_bar: Optional[int] = None,
                                   family: Optional[str] = None, subdiv: int = 2,
                                   explore_shifts: bool = True) -> dict[str, Any]:
        """Stack Outgoing Track A and Incoming Track B on one shared mix timeline (`PWV7` waveform + planned EQ + `PVDI` vocal + timestamped lyrics). Pass `(a_id, b_id)` or `(plan_id, pos)`. Visually exposes lyric collisions, call-and-response pockets, pre-drop vocal setups, and nearby bar/sub-bar shift alternatives."""
        return public(eng().inspect_transition_overlay(
            a_id=a_id, b_id=b_id, plan_id=plan_id, pos=pos, profile=profile,
            a_cut_bar=a_cut_bar, b_in_bar=b_in_bar, b_land_bar=b_land_bar,
            family=family, subdiv=subdiv, explore_shifts=explore_shifts,
        ))

    @mcp.tool
    def investigate_track(track_id: str, transcribe_anomalies: bool = True) -> dict[str, Any]:
        """Run deeper alternate-analysis discovery lenses whenever a track looks non-standard: compares competing payoffs (Drop 1 vs Drop 2 with lyrics & energy), unpacks lyric-vs-`PVDI` divergence (transcribing unmatched MV dialogue skits or remix vocal chops via local Whisper when `transcribe_anomalies=True`), and evaluates competing tempo/beat-phase hypotheses."""
        return public(eng().investigate_track(track_id, transcribe_anomalies=transcribe_anomalies))

    @mcp.tool
    def check_grid(track_id: str) -> dict[str, Any]:
        """Is the beat grid's downbeat where the music's sections change? Flags grids that are a beat or half a bar off and suggests a beat offset."""
        from .features import check_grid as cg
        return cg(eng().features(track_id))

    @mcp.tool
    def find_drops(track_id: str, top: int = 6) -> list[dict]:
        """Landing candidates (drops / hook starts) ranked by how hard the sound changes and the bass comes in."""
        from .features import find_drops as fd
        return fd(eng().features(track_id), top=top)

    @mcp.tool
    def set_landing(track_id: str, bar: int, verified_by: str = "ear", note: Optional[str] = None) -> dict[str, Any]:
        """Store the bar a track should land on (its hook/drop). verified_by: 'ear' (you listened), 'hint' (approximate; the planner may move it a few bars to the strongest change)."""
        eng().store.set_landing(track_id, bar, source=verified_by, note=note)
        return {"ok": True, "track_id": track_id, "bar": bar, "source": verified_by}

    @mcp.tool
    def set_entry(track_id: str, bar: Optional[int] = None, note: Optional[str] = None) -> dict[str, Any]:
        """Pin the exact bar a track enters on (`IN START`, e.g. bar 1 for cold vocal intro or bar 33 for breakdown build). bar=None removes the pin."""
        eng().store.set_entry_pin(track_id, bar, note)
        return {"ok": True, "track_id": track_id, "bar": bar}

    @mcp.tool
    def set_exit(track_id: str, bar: Optional[int] = None, note: Optional[str] = None) -> dict[str, Any]:
        """Pin the bar a track must leave on (OUT DONE). bar=None removes the pin."""
        eng().store.set_exit_pin(track_id, bar, note)
        return {"ok": True, "track_id": track_id, "bar": bar}

    @mcp.tool
    def set_grid_fix(track_id: str, beat_offset: int, note: Optional[str] = None) -> dict[str, Any]:
        """Record that a track's real bars start `beat_offset` beats from rekordbox's grid bars (e.g. -2 when every drop lands on beat 3). Cues are then placed on the real bar."""
        eng().store.set_grid_fix(track_id, beat_offset, note)
        return {"ok": True, "track_id": track_id, "beat_offset": beat_offset}

    @mcp.tool
    def pin_transition(a_id: str, b_id: str, family: Optional[str] = None, technique: Optional[str] = None,
                       note: Optional[str] = None) -> dict[str, Any]:
        """Force how A goes into B: family 'blend' or 'cut', and/or a technique (vocalover, handoff, bassswap, filter, tease, echo, wash, roll, cut, brake, stop). Both None removes the pin."""
        eng().store.set_pair_pin(a_id, b_id, family, technique, note)
        return {"ok": True}

    @mcp.tool
    def score_transition(a_id: str, b_id: str, profile: str = "kpop", a_land: Optional[int] = None,
                         b_land: Optional[int] = None) -> dict[str, Any]:
        """Best way from A into B (exit bar, blend or cut), with QA flags: vocal stacking, bass overlap, landing on a break, weak/flat landing, key clash, tempo too wide, grid problems, plus a risk score."""
        return public(eng().score_transition(a_id, b_id, profile, a_land, b_land))

    @mcp.tool
    def plan_set(playlist_id: str, profile: str = "festival_edm", opener: Optional[str] = None,
                 closer: Optional[str] = None, pins: Optional[dict] = None, name: Optional[str] = None,
                 respect_cues: bool = True) -> dict[str, Any]:
        """Plan every landing, exit, technique and cue for a playlist in its current order. By default (`respect_cues=True`), honours your existing hand-set Rekordbox `master.db` `IN`/`DROP`/`OUT DONE` cues as locked anchors alongside stored pins. Read-only for rekordbox."""
        p = eng().plan_set(playlist_id=playlist_id, profile=profile, opener=opener, closer=closer,
                           pins=pins, name=name, respect_cues=respect_cues)
        return public({"plan_id": p["plan_id"], "summary": p["summary"], "warnings": p["warnings"],
                       "transitions": [{k: r[k] for k in ("a", "b", "family", "technique", "out_done", "b_land", "note")}
                                       for r in p["transitions"]]})

    @mcp.tool
    def list_plans(playlist_id: Optional[str] = None) -> list[dict]:
        """Saved plans, newest first."""
        return eng().store.plans(playlist_id)

    @mcp.tool
    def diff_plan(plan_id: int, safety_loops: Optional[bool] = None,
                  pad_mode: Optional[str] = None) -> dict[str, Any]:
        """What apply_plan would change: cues to add, engine-owned cues to delete, matching cues to adopt, and foreign (hand-set) cues left untouched. safety_loops=True adds auto-engaging ActiveLoop=1 exit loops; pad_mode='abcd' adds MIX IN / DROP / MIX OUT / SAFETY LOOP hot cue pads (shifting to E..P if A..D have hand-set cues)."""
        d = eng().diff_plan(plan_id, safety_loops=safety_loops, pad_mode=pad_mode)
        return {"counts": d["counts"], "safety_loops": d["safety_loops"], "pad_mode": d["pad_mode"],
                "add": d["add"][:40], "delete": d["delete"][:40], "foreign": d["foreign"][:40],
                "uncoloured_foreign": d["uncoloured_foreign"]}

    @mcp.tool
    def apply_plan(plan_id: int, dry_run: bool = True, safety_loops: Optional[bool] = None,
                   pad_mode: Optional[str] = None) -> dict[str, Any]:
        """Write a plan's cues (memory cues + optional ActiveLoop=1 safety loops & ledger-safe A/B/C/D hot cue pads) to rekordbox. Defaults come from the plan's profile (`festival_edm` enables both!). Hand-set cues are never touched. dry_run=False needs rekordbox CLOSED."""
        d = eng().apply_plan(plan_id, dry_run=dry_run, safety_loops=safety_loops, pad_mode=pad_mode)
        if dry_run:
            return {"dry_run": True, "counts": d["counts"], "safety_loops": d["safety_loops"], "pad_mode": d["pad_mode"]}
        return d

    @mcp.tool
    def preview_transition(plan_id: int, pos: int, path: Optional[str] = None, hi_fi: bool = True) -> dict[str, Any]:
        """Render a ~20-second audio preview of transition #pos (1-based) in a saved plan, using 44.1 kHz stereo Signalsmith Stretch + Pedalboard FX on local files (`hi_fi=True`) or ANLZ sonification on streamed tracks."""
        return public(eng().preview_transition(plan_id, pos, path, hi_fi=hi_fi))

    @mcp.tool
    def render_set_mix(plan_id: int, path: Optional[str] = None, max_solo_bars: int = 24) -> dict[str, Any]:
        """Render a continuous 44.1 kHz stereo 'Car Test' mix of an entire saved plan onto `D:/dj-setbox/previews/` with chapter timestamps so you can audition the whole set before touching a controller."""
        return public(eng().render_set_mix(plan_id=plan_id, path=path, max_solo_bars=max_solo_bars))

    @mcp.tool
    def render_stem_edits(plan_id: int, mode: str = "board_first", stem_quality: str = "pro",
                          out_dir: Optional[str] = None) -> dict[str, Any]:
        """Build playlist stem edits + Rekordbox XML in `D:/dj-setbox/edits/plan-<id>/`. Default `mode='board_first'` keeps 100% separate tracks for live controller mixing (stamping Saved Word-Loop Pad E on wordplays and rendering single-track `[Stem-Clean Intro]` `.flac` files ONLY when incoming drums/bass/vocals clash). Pass `mode='option_c'` if you also want 2-in-1 pre-baked bridges."""
        return public(eng().render_stem_edits(plan_id=plan_id, mode=mode, stem_quality=stem_quality, out_dir=out_dir))

    @mcp.tool
    def build_board_pack(plan_id: int, stem_quality: str = "pro", out_dir: Optional[str] = None) -> dict[str, Any]:
        """Build a Board-First Rekordbox Pack (`rekordbox_edits.xml` + single-track `[Stem-Clean Intro]` `.flac` files only where stems clash, plus all custom `Pads A-E` including `Pad E` 1-beat word loops—zero 2-in-1 mashups so you perform every transition live on your board)."""
        return public(eng().render_stem_edits(plan_id=plan_id, mode="board_first",
                                              stem_quality=stem_quality, out_dir=out_dir))

    @mcp.tool(meta=MODEL_AND_APP_META)
    def separate_track_stems(track_id: str, quality: str = "pro", transcribe: bool = True,
                             refresh: bool = False) -> dict[str, Any]:
        """Run GPU 4-stem separation (`vocals`, `drums`, `bass`, `other`) onto `D:/dj-setbox/stems/` (`quality='pro'` uses `BS-RoFormer` 12.98 dB SDR studio vocals; `quality='fast'` uses GPU `HDemucs`) and optionally align/transcribe isolated vocals."""
        from . import audio as _audio, stems as _stems
        e = eng()
        f = e.features(str(track_id))
        if not _audio.is_local_audio(f.folder_path):
            raise ValueError(f"track {track_id} has no local audio file")
        sep = _stems.separate_track_stems(f.id, Path(f.folder_path), quality=quality, refresh=refresh)
        if transcribe:
            _audio.deep_analyze_track(f, store=e.store, refresh=True, lib=e.lib,
                                      transcribe_missing=True, separate_stems=True, stem_quality=quality)
        return public({
            "track_id": f.id, "title": f.title, "quality": sep["quality"],
            "cache_dir": sep["cache_dir"], "paths": sep["paths"],
            "hook_words": (f.deep or {}).get("hook_words") or [],
        })

    @mcp.tool(meta=MODEL_AND_APP_META)
    def snap_board_word_loop(a_id: str, b_id: str, loop_word: str = "girls",
                             target_exit_sec: Optional[float] = None, b_beat1_sec: Optional[float] = None,
                             loop_beats: float = 1.0, tempo_source: str = "b",
                             stem_quality: str = "pro", save_pads: bool = True) -> dict[str, Any]:
        """Locate an exact plosive + `5.5-12 kHz` sibilant-verified vocal word pocket on Outgoing Track A (`a_id`) and lock a controller-playable Saved Hot Loop (`Pad E` cyan `WORD LOOP`) on Track A plus a consonant-pickup-compensated `Pad A` (`MIX IN`) on Incoming Track B (`b_id`)."""
        return public(eng().workbench_word_loop(
            a_id=a_id, b_id=b_id, loop_word=loop_word, target_exit_sec=target_exit_sec,
            b_beat1_sec=b_beat1_sec, loop_beats=loop_beats, tempo_source=tempo_source,
            stem_quality=stem_quality, save_pads=save_pads,
        ))

    @mcp.tool
    def simulate_board_transition(a_id: str, b_id: str, mode: str = "word_loop",
                                  loop_start_sec: Optional[float] = None, loop_end_sec: Optional[float] = None,
                                  loop_repeats: int = 5, a_cut_sec: Optional[float] = None,
                                  b_cue_sec: Optional[float] = None, overlap_sec: float = 0.0,
                                  b_clean_intro: bool = False) -> dict[str, Any]:
        """Render a `< 1s` authentic live-controller `.wav` simulation onto `D:/dj-setbox/previews/` (`mode='word_loop'` repeats Track A's actual audio across `[loop_start_sec..loop_end_sec]` `loop_repeats` times like holding Pad E on a CDJ/DDJ, then triggers Track B at `b_cue_sec`; `mode='blend'`/`'cut'` simulates EQ/fader transitions with optional Stem-Clean Intro)."""
        e = eng()
        if mode == "word_loop" and (loop_start_sec is None or loop_end_sec is None):
            pads_a = e.store.custom_pads([str(a_id)]).get(str(a_id), [])
            pad_e = next((p for p in pads_a if p["slot"] == "E" and p.get("loop_end_sec")), None)
            if pad_e:
                loop_start_sec = float(pad_e["position_sec"])
                loop_end_sec = float(pad_e["loop_end_sec"])
        if b_cue_sec is None:
            pads_b = e.store.custom_pads([str(b_id)]).get(str(b_id), [])
            pad_a = next((p for p in pads_b if p["slot"] == "A"), None)
            if pad_a:
                b_cue_sec = float(pad_a["position_sec"])
        return public(e.workbench_simulate_board(str(a_id), str(b_id), {
            "mode": mode, "loop_start_sec": loop_start_sec, "loop_end_sec": loop_end_sec,
            "loop_repeats": loop_repeats, "a_cut_sec": a_cut_sec, "b_cue_sec": b_cue_sec,
            "overlap_sec": overlap_sec, "b_clean_intro": b_clean_intro,
        }))

    @mcp.tool
    def inspect_workbench_pair(a_id: Optional[str] = None, b_id: Optional[str] = None,
                               plan_id: Optional[int] = None, pos: Optional[int] = None,
                               profile: str = "festival_edm") -> dict[str, Any]:
        """Board-First Transition Inspector for `(a_id, b_id)` or `(plan_id, pos)`: returns active controller `Pads A-H` (including Saved Word Loops), stem-clash percentages (vocal overlap, intro bass/kick, COCOLA harmonic/percussive coherence), `[Stem-Clean Intro]` recommendation, shared wordplay/rhyme hooks, and knob-clock controller steps."""
        wb = eng().workbench_pair(a_id=a_id, b_id=b_id, plan_id=plan_id, pos=pos, profile=profile)
        # Strip bulky 25 Hz waveform arrays so LLM context stays crisp & fast
        for dk in ("deck_a", "deck_b"):
            wf = wb[dk].get("waveform") or {}
            wb[dk]["waveform"] = {"has_stems": wf.get("has_stems"), "stem_quality": wf.get("stem_quality")}
            wb[dk].pop("lyric_words", None)
            wb[dk].pop("bars", None)
        return public(wb)

    @mcp.tool(meta=MODEL_AND_APP_META)
    def pin_workbench_transition(
        a_id: str, b_id: str, plan_id: Optional[int] = None, pos: Optional[int] = None,
        family: Optional[str] = None, technique: Optional[str] = None,
        out_done_bar: Optional[int] = None, b_in_bar: Optional[int] = None, b_land_bar: Optional[int] = None,
        b_stem_pref: Optional[str] = None, b_strip_stems: Optional[list[str]] = None,
        pads_a: Optional[list[dict]] = None, pads_b: Optional[list[dict]] = None,
        profile: str = "festival_edm",
    ) -> dict[str, Any]:
        """Save & pin controller pads (`pads_a` / `pads_b` slots `A-H` with `sec` & optional `end_sec` loop), bar points, technique (`wordloop`, `bassswap`, `dropswap`, etc.), and Track B `[Stem-Clean Intro]` mode (`'auto'|'force_clean'|'original'`) into `engine.db` (and update `plan_id` in place if given)."""
        wb = eng().workbench_pin_transition({
            "a_id": a_id, "b_id": b_id, "plan_id": plan_id, "pos": pos, "profile": profile,
            "family": family, "technique": technique,
            "out_done_bar": out_done_bar, "b_in_bar": b_in_bar, "b_land_bar": b_land_bar,
            "b_stem_pref": b_stem_pref, "b_strip_stems": b_strip_stems,
            "pads_a": pads_a, "pads_b": pads_b,
        })
        return public({
            "ok": True,
            "transition": wb["transition"],
            "pads_a": wb["deck_a"]["pads"],
            "pads_b": wb["deck_b"]["pads"],
            "stem_clash": wb["stem_clash"],
        })

    @mcp.tool
    def discover_library_anchors(track_ids: list[str]) -> dict[str, Any]:
        """Read your existing hand-set Rekordbox `master.db` cues (`IN`, `IN DONE`, `OUT START`, `OUT DONE`) on `track_ids` and return their mapped bar/second anchor points."""
        return public(eng().discover_library_anchors(track_ids))

    @mcp.tool
    def render_wordplay_bridge(a_id: str, b_id: str, loop_word: str = "girls", loop_count: int = 5,
                               beat_subdiv: float = 1.0, a_word_start_sec: Optional[float] = None,
                               a_word_end_sec: Optional[float] = None, path: Optional[str] = None,
                               stem_quality: str = "pro") -> dict[str, Any]:
        """Render a surgical DJ Word-Loop Bridge (`.flac` + Rekordbox XML): plays Track A into `loop_word`, catches and beat-loops Track A's isolated vocal singing `loop_word` `loop_count` times (e.g. 5x 'girls girls girls girls girls') at Track B's BPM, and hands off on the exact next beat into Track B's hook."""
        return public(eng().render_wordplay_bridge(
            a_id=a_id, b_id=b_id, loop_word=loop_word, loop_count=loop_count,
            beat_subdiv=beat_subdiv, a_word_start_sec=a_word_start_sec,
            a_word_end_sec=a_word_end_sec, path=path, stem_quality=stem_quality,
        ))

    @mcp.tool
    def ml_status() -> dict[str, Any]:
        """Check `D:/dj-setbox` storage directories and local CUDA / neural model availability."""
        return public(eng().ml_status())

    @mcp.tool
    def render_run_sheet(plan_id: int, path: Optional[str] = None, title: Optional[str] = None) -> dict[str, Any]:
        """Write a self-contained HTML run sheet for a plan (BPM arc, technique legend, a card per transition with cue bars/times, QA flags and Works/Doesn't rating buttons)."""
        return eng().render_run_sheet(plan_id, path, title)

    @mcp.tool
    def import_seed(path: str, playlist_id: Optional[str] = None, adopt: bool = True) -> dict[str, Any]:
        """Load a seed JSON (names, landings, pins, a reference plan) into the engine store and adopt matching library cues into the ledger. No rekordbox writes."""
        return eng().import_seed(path, playlist_id, adopt)

    @mcp.tool
    def resolve_names(playlist_id: str, overwrite: bool = False) -> dict[str, Any]:
        """Readable titles for streamed tracks rekordbox stores encrypted ($A7:...), via Spotify's public oEmbed. Saved as display names in the engine store; rekordbox is not changed."""
        return eng().resolve_names(playlist_id, overwrite=overwrite)

    @mcp.tool
    def set_display_name(track_id: str, title: str, artist: str = "") -> dict[str, Any]:
        """Set the name the engine uses for a track in cue comments, run sheets and the app (rekordbox is not changed)."""
        eng().store.set_name(track_id, title, artist, source="manual")
        return {"ok": True}

    # ---------------------------------------------------------------- phase 2: audition
    @mcp.tool
    def audition_queue(plan_id: int, limit: Optional[int] = None) -> dict[str, Any]:
        """Untested transitions of a plan, riskiest first (QA flags + tempo gap)."""
        return eng().audition_queue(plan_id, limit)

    @mcp.tool
    def stage_audition(plan_id: int, pairs: Optional[list] = None, limit: int = 10, playlist_name: str = "Audition",
                       dry_run: bool = True) -> dict[str, Any]:
        """Set up pairs to audition on the decks: writes their plan cues (ledger-safe) and fills an 'Audition' playlist A1,B1,A2,B2...; returns deck steps per pair. pairs: transition numbers or [a_id, b_id]; default = riskiest `limit`. dry_run=False needs rekordbox CLOSED."""
        return public(eng().stage_audition(plan_id, pairs, limit, playlist_name, dry_run))

    @mcp.tool
    def collect_ratings(plan_id: int) -> dict[str, Any]:
        """Read your verdicts from rekordbox: a GREEN hot cue near A's OUT DONE = works, RED = doesn't. Stores them as ratings."""
        return eng().collect_ratings(plan_id)

    @mcp.tool
    def import_ratings(payload: str) -> dict[str, Any]:
        """Import the JSON copied from the run sheet's 'Copy ratings' button."""
        return eng().import_ratings(payload)

    # ---------------------------------------------------------------- phase 3: optimizer
    @mcp.tool
    def optimize_set(playlist_id: str, constraints: Optional[dict] = None, profile: Optional[str] = None,
                     keep_order: bool = False, free_landings: bool = False, iters: Optional[int] = None,
                     name: Optional[str] = None, respect_cues: bool = True) -> dict[str, Any]:
        """Optimise a crate into a set: order (simulated annealing with pins and an energy curve) then every landing/exit (exact DP). By default (`respect_cues=True`), honours your hand-set Rekordbox `master.db` cues as locked anchors. Saves a plan."""
        p = eng().optimize_set(playlist_id=playlist_id, constraints=constraints, profile=profile, keep_order=keep_order,
                               free_landings=free_landings, iters=iters, name=name, respect_cues=respect_cues)
        return public({"plan_id": p.get("plan_id"), "summary": p["summary"], "optimizer": p["optimizer"],
                       "order": [t["info"]["title"] for t in p["tracks"]], "warnings": p["warnings"]})

    @mcp.tool
    def parse_constraints(text: str, playlist_id: str) -> dict[str, Any]:
        """Turn a plain-English request ("open on X, peak at 160 in the last third, no two PinkPantheress back to back") into the constraints JSON for optimize_set. Uses the Sonnet tier; needs ANTHROPIC_API_KEY."""
        return eng().parse_constraints(text, playlist_id)

    @mcp.tool
    def list_profiles() -> dict[str, Any]:
        """Genre profiles available to plan_set / optimize_set."""
        from . import profiles
        return {p: profiles.load(p)["description"] for p in profiles.available()}

    # ---------------------------------------------------------------- phase 4: learning
    @mcp.tool
    def train_model(profile: str = "kpop", force_active: bool = False) -> dict[str, Any]:
        """Fit transition weights from your ratings (+ weak tracklist labels). The model only steers planning once it has 100+ ratings and beats the hand score on held-out data."""
        return eng().train(profile, force_active)

    @mcp.tool
    def import_tracklist(text: str, profile: str = "kpop", name: str = "", dj: str = "", url: str = "",
                         use_llm: bool = False, playlist_id: Optional[str] = None) -> dict[str, Any]:
        """Learn from a pro mix's tracklist with start times (one 'mm:ss Artist - Title' per line): matches lines to your library, estimates play lengths and exits from the grid, stores weak training labels. use_llm=True asks the Haiku tier to match leftovers."""
        return eng().import_tracklist(text, profile, name, dj, url, use_llm, playlist_id)

    @mcp.tool
    def critique_plan(plan_id: int) -> str:
        """An Opus-tier DJ critique of a saved plan (needs ANTHROPIC_API_KEY)."""
        return eng().critique(plan_id)

    # ---------------------------------------------------------------- phase 5: export & Antigravity MCP App
    @mcp.tool
    def export_plan(plan_id: int, fmt: str = "rekordbox_xml", path: Optional[str] = None) -> dict[str, Any]:
        """Export a plan: rekordbox_xml (local files + memory cues), m3u8, serato_crate (order only), json."""
        return eng().export_plan(plan_id, fmt, path)

    def _default_workbench_payload(
        a_id: Optional[str] = None, b_id: Optional[str] = None,
        plan_id: Optional[int] = None, pos: Optional[int] = None,
        playlist_id: Optional[str] = None, profile: str = "festival_edm",
    ) -> dict[str, Any]:
        e = eng()
        pls = [p for p in e.lib.playlists() if p["type"] == "playlist" and (p["tracks"] or 0) >= 2]
        chosen_pl = playlist_id
        if not chosen_pl and pls:
            kkg = next((p["id"] for p in pls if "kkg drop set v5" in (p["name"] or "").lower()), None)
            chosen_pl = kkg or pls[0]["id"]
        crate_rows = e.crate(chosen_pl) if chosen_pl else []
        if plan_id is None and not (a_id and b_id) and len(crate_rows) >= 2:
            bway_i = next((i for i, r in enumerate(crate_rows[:-1]) if "broadway girls" in (r["title"] or "").lower()), 0)
            a_id = crate_rows[bway_i]["id"]
            b_id = crate_rows[bway_i + 1]["id"]
        wb = e.workbench_pair(a_id=a_id, b_id=b_id, plan_id=plan_id, pos=pos, profile=profile) if (plan_id is not None or (a_id and b_id)) else None
        from . import profiles as _profs
        return public({
            "playlist_id": chosen_pl,
            "playlists": pls[:60],
            "crate": crate_rows[:200],
            "profiles": {p: _profs.load(p)["description"] for p in _profs.available()},
            "ml": e.ml_status(),
            "rekordbox_running": e.lib.rekordbox_running(),
            "workbench": wb,
        })

    @mcp.tool(name="open_workbench", title="Transition Workbench", meta=WORKBENCH_PANE_META)
    def open_workbench(
        a_id: Optional[str] = None, b_id: Optional[str] = None,
        plan_id: Optional[int] = None, pos: Optional[int] = None,
        playlist_id: Optional[str] = None, profile: str = "festival_edm",
    ) -> CallToolResult:
        """Open the interactive Dual-Deck Board-First Transition Workbench in Antigravity's Side Pane or Sidebar (4-stem & RGB waveforms, clickable lyric word-loop Pad E snapper, live WebAudio pad sampler, and Rekordbox cue/pack controls). All arguments are optional."""
        state_data = _default_workbench_payload(
            a_id=a_id, b_id=b_id, plan_id=plan_id, pos=pos, playlist_id=playlist_id, profile=profile,
        )
        wb = state_data.get("workbench")
        summary = (
            f"Opened Transition Workbench: {wb['deck_a']['title']} ({wb['deck_a']['bpm']} BPM) -> "
            f"{wb['deck_b']['title']} ({wb['deck_b']['bpm']} BPM)."
            if wb else "Opened DJ-Setbox Transition Workbench."
        )
        return CallToolResult(
            content=[TextContent(type="text", text=summary)],
            structuredContent=state_data,
        )

    @mcp.tool(meta=APP_ONLY_META)
    def wb_app_load_crate(playlist_id: str) -> dict[str, Any]:
        e = eng()
        return public({"playlist_id": playlist_id, "crate": e.crate(playlist_id)[:200],
                       "plans": e.store.plans(playlist_id)})

    @mcp.tool(meta=APP_ONLY_META)
    def wb_app_pair(a_id: Optional[str] = None, b_id: Optional[str] = None,
                    plan_id: Optional[int] = None, pos: Optional[int] = None,
                    profile: str = "festival_edm") -> dict[str, Any]:
        return public(eng().workbench_pair(a_id=a_id, b_id=b_id, plan_id=plan_id, pos=pos, profile=profile))

    @mcp.tool(meta=APP_ONLY_META)
    def wb_app_audio_window(track_id: str, start_sec: float = 0.0, dur_sec: float = 24.0) -> dict[str, Any]:
        """Return base64 mono/stereo 22.05 kHz WAV slice (<450 KB) for zero-latency WebAudio pad playback inside the MCP App iframe."""
        from . import audio as _audio, stems as _stems
        f = eng().features(str(track_id))
        if not _audio.is_local_audio(f.folder_path):
            raise ValueError(f"track {track_id} has no local audio")
        s0 = max(0.0, float(start_sec))
        dur = max(0.5, min(28.0, float(dur_sec)))
        stereo, sr = _stems.decode_stereo(Path(f.folder_path), target_sr=22050, start_sec=s0, duration_sec=dur)
        mono_pcm = np.clip(np.round(stereo.mean(axis=0) * 32767.0), -32768, 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(mono_pcm.tobytes())
        return {
            "start_sec": round(s0, 3),
            "wav_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
        }

    @mcp.tool(meta=APP_ONLY_META)
    def wb_app_simulate(a_id: str, b_id: str, params: dict) -> dict[str, Any]:
        from . import stems as _stems
        res = eng().workbench_simulate_board(str(a_id), str(b_id), params)
        stereo, sr = _stems.decode_stereo(Path(res["path"]), target_sr=22050)
        mono_pcm = np.clip(np.round(stereo.mean(axis=0) * 32767.0), -32768, 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(mono_pcm.tobytes())
        return {
            "handoff_at_sec": res["handoff_at_sec"],
            "duration_sec": res["duration_sec"],
            "data_uri": "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
        }

    @mcp.resource(
        WORKBENCH_URI,
        name="DJ Setbox Transition Workbench",
        mime_type="text/html;profile=mcp-app",
        meta={"ui": {"prefersBorder": False}},
    )
    def workbench_mcp_app_html() -> str:
        static_dir = Path(__file__).resolve().parents[1] / "webapp" / "static"
        bundled = static_dir / "mcp_workbench.html"
        if bundled.is_file():
            return bundled.read_text(encoding="utf-8")
        return (static_dir / "index.html").read_text(encoding="utf-8")
