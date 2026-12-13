"""Engine facade: the one object MCP tools, the web app and the CLI talk to.

It owns a rbcore.Library (rekordbox) and a Store (engine DB), loads cached features, turns
stored pins into PlanInputs, runs the planner/optimizer and persists results.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .. import rbcore
from . import apply as _apply
from . import features as _features
from . import planner as _planner
from . import profiles as _profiles
from .store import Store


class Engine:
    def __init__(self, lib: Optional[rbcore.Library] = None, store: Optional[Store] = None):
        self.lib = lib or rbcore.Library()
        self.store = store or Store()

    # ------------------------------------------------------------------ features
    def features(self, track_id: str, refresh: bool = False) -> _features.TrackFeatures:
        f = _features.load(self.lib, self.store, str(track_id), refresh=refresh)
        nm = self.store.names().get(str(track_id))      # display names (seed / oEmbed / manual) win everywhere
        if nm:
            f.title = nm["title"] or f.title
            f.artist = nm["artist"] if nm["artist"] is not None else f.artist
        return f

    def features_many(self, track_ids: list[str], refresh: bool = False) -> list[_features.TrackFeatures]:
        return [self.features(t, refresh) for t in track_ids]

    def playlist_ids(self, playlist_id: str) -> list[str]:
        return [str(r["id"]) for r in self.lib.playlist_tracks(str(playlist_id))]

    def analyze_track(self, track_id: str, refresh: bool = False) -> dict:
        from . import overlay as _overlay
        f = self.features(track_id, refresh)
        land = self.store.landings().get(str(track_id))
        drops = _features.find_drops(f)
        ar, va, te = f.emotion_win(1, f.n_bars + 1)
        main_drop = (land or {}).get("bar") or (drops[0]["bar"] if drops else _planner.first_land(f, edm_mode=True))
        trig = _overlay.discover_track_triggers(f, lib=self.lib, transcribe_anomalies=False)
        return {
            "id": f.id, "title": f.title, "artist": f.artist, "bpm": f.bpm, "camelot": f.camelot,
            "mood": f.mood, "bank": f.bank, "groove_type": f.groove_type, "beat_profile": f.beat_profile,
            "bars": f.n_bars, "bar_sec": round(f.bar_sec, 3), "phrases": f.phrases,
            "edm_sections": f.edm_sections,
            "emotion": {"arousal": round(ar, 3), "valence": round(va, 3), "tension": round(te, 3)},
            "chorus_starts": f.chorus_starts(), "drops": drops,
            "entry_options": f.entry_points_for(int(main_drop)),
            "grid": _features.check_grid(f), "landing": land,
            "entry_pin": self.store.entry_pins().get(str(track_id)),
            "grid_fix": self.store.grid_fixes().get(str(track_id), 0),
            "triggers": trig["triggers"],
            "deep": f.deep, "warnings": f.warnings,
        }

    def deep_analyze(self, track_id: Optional[str] = None, playlist_id: Optional[str] = None,
                     fetch_lyrics: Any = None, refresh: bool = False,
                     transcribe_missing: bool = False, run_ml: bool = False,
                     separate_stems: bool = False, stem_quality: str = "fast") -> dict:
        """Tier-2/3 local audio, neural grid/structure (`Beat This!`, `EDMFormer`, `MuQ`), 4-stems & forced lyrics."""
        from . import audio as _audio
        if not track_id and not playlist_id:
            raise ValueError("give track_id or playlist_id")
        if track_id:
            f = self.features(track_id, refresh=refresh)
            return _audio.deep_analyze_track(
                f, store=self.store, fetch_lyrics=fetch_lyrics, refresh=refresh,
                lib=self.lib, transcribe_missing=transcribe_missing,
                run_ml=run_ml, separate_stems=separate_stems, stem_quality=stem_quality,
            )
        ids = self.playlist_ids(str(playlist_id))
        fs = self.features_many(ids, refresh=refresh)
        results = [
            _audio.deep_analyze_track(
                f, store=self.store, fetch_lyrics=fetch_lyrics, refresh=refresh,
                lib=self.lib, transcribe_missing=transcribe_missing,
                run_ml=run_ml, separate_stems=separate_stems, stem_quality=stem_quality,
            ) for f in fs
        ]
        wp = _audio.find_wordplay_pairs(fs)
        wp_rich = _audio.find_wordplay_pairs_rich(fs)
        titles = {f.id: f.title for f in fs}
        wordplay = [{"a_id": a, "b_id": b, "a_title": titles[a], "b_title": titles[b], "words": ws}
                    for (a, b), ws in list(wp.items())[:30]]
        divergent = [
            {"id": r["track_id"], "title": titles.get(r["track_id"], ""),
             "offset_sec": (r.get("lyric_alignment") or {}).get("global_offset_sec", 0.0),
             "unmatched_windows": len((r.get("lyric_alignment") or {}).get("unmatched_vocal_windows") or [])}
            for r in results
            if abs((r.get("lyric_alignment") or {}).get("global_offset_sec") or 0.0) >= 3.0
            or (r.get("lyric_alignment") or {}).get("unmatched_vocal_windows")
        ]
        grid_anomalies = [
            {"id": r["track_id"], "title": titles.get(r["track_id"], ""),
             "suggested_grid_fix": (r.get("ml_beats") or {}).get("suggested_grid_fix", 0),
             "phase_confidence": (r.get("ml_beats") or {}).get("phase_confidence", 0.0),
             "neural_bpm": (r.get("ml_beats") or {}).get("neural_bpm"),
             "skits": len((r.get("ml_beats") or {}).get("skit_windows") or [])}
            for r in results
            if r.get("ml_beats") and (
                int((r["ml_beats"]).get("suggested_grid_fix") or 0) != 0
                or (r["ml_beats"]).get("piecewise_phase")
                or (r["ml_beats"]).get("skit_windows")
                or (r["ml_beats"]).get("bpm_mismatch")
            )
        ]
        return {
            "tracks_analyzed": len(results),
            "local_audio_count": sum(1 for r in results if r.get("has_local_audio")),
            "decoded_harmony_count": sum(1 for r in results if r.get("overall_key")),
            "synced_lyrics_count": sum(1 for r in results if r.get("has_synced_lyrics")),
            "whisper_count": sum(1 for r in results if "whisper" in str(r.get("lyric_source") or "")),
            "forced_stem_lyrics_count": sum(1 for r in results if "forced" in str(r.get("lyric_source") or "") or str(r.get("lyric_source") or "").startswith("vocal_stem_")),
            "stems_count": sum(1 for r in results if r.get("has_stems")),
            "ml_beats_count": sum(1 for r in results if r.get("ml_beats")),
            "ml_struct_count": sum(1 for r in results if r.get("ml_struct")),
            "divergent_tracks": divergent[:25],
            "neural_grid_anomalies": grid_anomalies[:25],
            "wordplay_pairs": wordplay,
            "wordplay_rich": wp_rich[:30],
        }

    def inspect_track_overlay(self, track_id: str, start_bar: int = 1, end_bar: Optional[int] = None,
                              subdiv: int = 1, ensure_lyrics: bool = True, transcribe: bool = False) -> dict:
        """Single-track X-ray aligning 150 fps `PWV7` waveform + `PVDI` vocal + beat grid + timestamped lyrics."""
        from . import audio as _audio, overlay as _overlay
        f = self.features(track_id)
        if ensure_lyrics and (not f.deep or not f.deep.get("has_synced_lyrics") or transcribe):
            _audio.deep_analyze_track(f, store=self.store, refresh=transcribe and not (f.deep or {}).get("has_synced_lyrics"),
                                      lib=self.lib, transcribe_missing=transcribe)
        return _overlay.overlay_track(f, lib=self.lib, start_bar=start_bar, end_bar=end_bar, subdiv=subdiv)

    def inspect_transition_overlay(self, a_id: Optional[str] = None, b_id: Optional[str] = None,
                                   plan_id: Optional[int] = None, pos: Optional[int] = None,
                                   profile: str = "festival_edm", a_cut_bar: Optional[int] = None,
                                   b_in_bar: Optional[int] = None, b_land_bar: Optional[int] = None,
                                   family: Optional[str] = None, subdiv: int = 2,
                                   ensure_lyrics: bool = True, explore_shifts: bool = True) -> dict:
        """Shared-clock Deck A + Deck B waveform + EQ + timestamped lyric overlay & shift explorer."""
        from . import audio as _audio, overlay as _overlay
        from .audition import _transitions
        tx_dict: dict[str, Any]
        if plan_id is not None and pos is not None:
            plan = self.store.plan(int(plan_id))
            rows = _transitions(self, plan)
            row = next((r for r in rows if int(r["pos"]) == int(pos)), None)
            if row is None:
                raise ValueError(f"no transition #{pos} in plan {plan_id}")
            fa = self.features(row["a_id"])
            fb = self.features(row["b_id"])
            t_out = (plan["tracks"][int(pos) - 1].get("info") or {}).get("out") or {}
            tx_dict = {**row, "b_pickup_ms": t_out.get("b_pickup_ms", fb.pickup_offset_ms(row["b_in"]))}
        else:
            if not a_id or not b_id:
                raise ValueError("provide either (a_id, b_id) or (plan_id, pos)")
            fa, fb = self.features(str(a_id)), self.features(str(b_id))
            prof = _profiles.load(profile)
            inp = self.inputs([fa.id, fb.id])
            La = inp.landings.get(fa.id) or _planner.refine_landing(fa, _planner.first_land(fa, edm_mode=bool(prof.get("edm_mode"))), prof)
            Lb = b_land_bar or inp.landings.get(fb.id) or _planner.refine_landing(fb, _planner.first_land(fb, edm_mode=bool(prof.get("edm_mode"))), prof)
            sub = _planner.plan([fa, fb], _planner.PlanInputs(
                order=[fa.id, fb.id], landings={fa.id: La, fb.id: Lb},
                entry_pins={fb.id: int(b_in_bar)} if b_in_bar else {},
                exit_pins={fa.id: int(a_cut_bar)} if a_cut_bar else {},
                pair_pins={(fa.id, fb.id): {"family": family, "technique": None, "strict": True}} if family else {},
            ), prof)
            tx_dict = sub["transitions"][0]
        if ensure_lyrics:
            for tf in (fa, fb):
                if not tf.deep:
                    _audio.deep_analyze_track(tf, store=self.store, lib=self.lib)
        if a_cut_bar is not None:
            tx_dict["out_done"] = int(a_cut_bar)
        if b_in_bar is not None:
            tx_dict["b_in"] = int(b_in_bar)
        if b_land_bar is not None:
            tx_dict["b_land"] = int(b_land_bar)
        if family is not None:
            tx_dict["family"] = family
        return _overlay.overlay_transition(fa, fb, tx_dict, lib=self.lib, subdiv=subdiv, explore_shifts=explore_shifts)

    def investigate_track(self, track_id: str, ensure_lyrics: bool = True,
                          transcribe_anomalies: bool = True) -> dict:
        """Run multi-hypothesis anomaly triggers & alternate discovery lenses (competing drops, MV skits, tempo/grid)."""
        from . import audio as _audio, overlay as _overlay
        f = self.features(track_id)
        if ensure_lyrics and (not f.deep or not f.deep.get("has_synced_lyrics")):
            _audio.deep_analyze_track(f, store=self.store, lib=self.lib, transcribe_missing=transcribe_anomalies)
        return _overlay.discover_track_triggers(f, lib=self.lib, transcribe_anomalies=transcribe_anomalies)

    # ------------------------------------------------------------------ inputs & library cue anchoring
    def discover_library_anchors(self, track_ids: list[str]) -> dict[str, dict]:
        """Extract non-ledger hand-set `IN` / `IN DONE` / `OUT START` / `OUT DONE` cues from `master.db`
        so the planner can honour your existing Rekordbox cues as locked anchors instead of overwriting them."""
        ledger_ids = {str(r["cue_id"]) for r in self.store.ledger(track_ids)}
        anchors: dict[str, dict] = {}
        for tid in track_ids:
            tid_s = str(tid)
            try:
                f = self.features(tid_s)
                cues = self.lib.cues(self.lib.content(tid_s))
            except Exception:
                continue
            if not len(f.db):
                continue
            db_secs = np.array([float(f.times[j]) for j in f.db], dtype=float)
            rec: dict[str, Any] = {}
            for q in cues:
                if str(q.get("cue_id") or "") in ledger_ids:
                    continue
                cm = (q.get("comment") or "").strip().upper()
                sec = float(q.get("position_sec") or 0.0)
                near_bar = int(np.argmin(np.abs(db_secs - sec))) + 1
                if cm.startswith(("IN START", "MIX IN")):
                    rec.setdefault("entry_bar", near_bar)
                    rec.setdefault("entry_sec", round(sec, 3))
                elif cm.startswith(("IN DONE", "DROP")):
                    rec.setdefault("land_bar", near_bar)
                    rec.setdefault("land_sec", round(sec, 3))
                elif cm.startswith("IN:") or cm == "IN":
                    rec.setdefault("entry_bar", near_bar)
                    rec.setdefault("entry_sec", round(sec, 3))
                    rec.setdefault("land_bar", near_bar)
                elif cm.startswith(("OUT START", "MIX OUT")):
                    rec.setdefault("out_start_bar", near_bar)
                    rec.setdefault("out_start_sec", round(sec, 3))
                elif cm.startswith(("OUT DONE", "CUT")):
                    rec.setdefault("exit_bar", near_bar)
                    rec.setdefault("exit_sec", round(sec, 3))
            if rec:
                anchors[tid_s] = rec
        return anchors

    def inputs(self, order: list[str], pins: Optional[dict] = None, respect_cues: bool = False) -> _planner.PlanInputs:
        """Stored landings/pins for these tracks, with optional `master.db` cue anchoring and per-call overrides.

        pins (all optional): {landings: {id: bar}, entries: {id: bar}, exits: {id: bar},
                              hints: {id: bar}, pairs: [{a, b, family?, technique?}]}
        """
        pins = pins or {}
        fixed: dict[str, int] = {}
        hints: dict[str, int] = {}
        entries: dict[str, int] = {}
        exits: dict[str, int] = {}

        if respect_cues and not pins.get("ignore_library_cues"):
            lib_anc = self.discover_library_anchors(order)
            for tid, anc in lib_anc.items():
                if "land_bar" in anc:
                    fixed[tid] = int(anc["land_bar"])
                if "entry_bar" in anc:
                    entries[tid] = int(anc["entry_bar"])
                if "exit_bar" in anc:
                    exits[tid] = int(anc["exit_bar"])

        lands = self.store.landings()
        fixed.update({t: r["bar"] for t, r in lands.items() if r["source"] in ("ear", "seed") and t in order})
        hints.update({t: r["bar"] for t, r in lands.items() if r["source"] in ("auto", "hint") and t in order})
        fixed.update({str(k): int(v) for k, v in (pins.get("landings") or {}).items()})
        hints.update({str(k): int(v) for k, v in (pins.get("hints") or {}).items()})
        entries.update({t: int(round(b)) for t, b in self.store.entry_pins().items() if t in order})
        entries.update({str(k): int(v) for k, v in (pins.get("entries") or {}).items()})
        exits.update({t: b for t, b in self.store.exit_pins().items() if t in order})
        exits.update({str(k): int(v) for k, v in (pins.get("exits") or {}).items()})
        pairs = {k: {"family": v["family"], "technique": v["technique"], "strict": bool(v["strict"])}
                 for k, v in self.store.pair_pins().items()}
        for p in pins.get("pairs") or []:
            pairs[(str(p["a"]), str(p["b"]))] = {"family": p.get("family"), "technique": p.get("technique"),
                                                 "strict": True}
        names = {t: (r["title"], r["artist"]) for t, r in self.store.names().items()}
        return _planner.PlanInputs(order=list(order), landings=fixed, hints=hints, entry_pins=entries,
                                   exit_pins=exits, pair_pins=pairs, grid_fix=self.store.grid_fixes(), names=names)

    # ------------------------------------------------------------------ planning
    def plan_set(self, playlist_id: Optional[str] = None, order: Optional[list[str]] = None,
                 profile: str = "kpop", opener: Optional[str] = None, closer: Optional[str] = None,
                 pins: Optional[dict] = None, name: Optional[str] = None, save: bool = True,
                 use_model: bool = True, respect_cues: bool = False) -> dict:
        if order is None:
            if not playlist_id:
                raise ValueError("give playlist_id or order")
            order = self.playlist_ids(playlist_id)
        order = [str(t) for t in order]
        if opener:
            order = [str(opener)] + [t for t in order if t != str(opener)]
        if closer:
            order = [t for t in order if t != str(closer)] + [str(closer)]
        prof = _profiles.load(profile)
        fs = self.features_many(order)
        inp = self.inputs(order, pins, respect_cues=respect_cues)
        extra = self._model_cost(profile) if use_model else None
        p = _planner.plan(fs, inp, prof, extra=extra)
        if save:
            pid = self.store.save_plan(playlist_id=playlist_id, name=name or f"plan {profile}", profile=profile,
                                       params={"pins": pins or {}, "opener": opener, "closer": closer,
                                               "model": bool(extra), "respect_cues": bool(respect_cues)},
                                       summary=p["summary"] | {"warnings": p["warnings"]},
                                       tracks=p["tracks"], cues=p["cues"])
            p["plan_id"] = pid
        return p

    def _model_cost(self, profile: str):
        from . import learn
        return learn.active_cost(self.store, profile)

    def score_transition(self, a_id: str, b_id: str, profile: str = "kpop",
                         a_land: Optional[int] = None, b_land: Optional[int] = None) -> dict:
        from .qa import transition_report
        prof = _profiles.load(profile)
        fa, fb = self.features(a_id), self.features(b_id)
        inp = self.inputs([str(a_id), str(b_id)])
        La = a_land or inp.landings.get(str(a_id)) or _planner.refine_landing(fa, _planner.first_land(fa), prof)
        Lb = b_land or inp.landings.get(str(b_id)) or _planner.refine_landing(fb, _planner.first_land(fb), prof)
        return transition_report(fa, fb, La, Lb, prof)

    # ------------------------------------------------------------------ apply
    def diff_plan(self, plan_id: int, safety_loops: Optional[bool] = None,
                  pad_mode: Optional[str] = None) -> dict:
        return _apply.diff_plan(self.lib, self.store, plan_id, safety_loops=safety_loops, pad_mode=pad_mode)

    def apply_plan(self, plan_id: int, dry_run: bool = True, safety_loops: Optional[bool] = None,
                   pad_mode: Optional[str] = None) -> dict:
        return _apply.apply_plan(self.lib, self.store, plan_id, dry_run=dry_run,
                                 safety_loops=safety_loops, pad_mode=pad_mode)

    # ------------------------------------------------------------------ seed import
    def import_seed(self, path: str | Path, playlist_id: Optional[str] = None, adopt: bool = True) -> dict:
        """Load a seed file (landings, pins, names, a reference plan and its cues) into the store.

        Format (JSON): {order, names: {id: {title, artist}}, landing: {id: bar}, exit_pin: {id: bar},
        family_pin: [[a, b, fam]], tech_pin: [[a, b, tech]], half_grid: [id] | grid_fix: {id: offset},
        plan: {id: {pos, s, L, E, fam, tech, ov}}, cues: {id: {cues: [[bar, beat, color, comment]]}}}
        """
        seed = json.loads(Path(path).read_text(encoding="utf-8"))
        st = self.store
        for tid, nm in (seed.get("names") or {}).items():
            st.set_name(tid, nm.get("title"), nm.get("artist"), source="seed")
        for tid, bar in (seed.get("landing") or {}).items():
            st.set_landing(tid, int(bar), source="seed")
        for tid, bar in (seed.get("exit_pin") or {}).items():
            st.set_exit_pin(tid, int(bar), note="seed")
        for tid in seed.get("half_grid") or []:
            st.set_grid_fix(tid, -2, note="grid half a bar off (seed)")
        for tid, off in (seed.get("grid_fix") or {}).items():
            st.set_grid_fix(tid, int(off), note="seed")
        fam = {(a, b): f for a, b, f in seed.get("family_pin") or []}
        tech = {(a, b): t for a, b, t in seed.get("tech_pin") or []}
        for k in set(fam) | set(tech):
            # imported technique choices are soft (kept only where they still suit); family pins are kept
            st.set_pair_pin(k[0], k[1], family=fam.get(k), technique=tech.get(k), note="seed", strict=False)
        out: dict[str, Any] = {"names": len(seed.get("names") or {}), "landings": len(seed.get("landing") or {}),
                               "exit_pins": len(seed.get("exit_pin") or {}), "pair_pins": len(set(fam) | set(tech))}
        if seed.get("plan") and seed.get("cues"):
            order = seed["order"]
            tracks = []
            for tid in order:
                r = seed["plan"][tid]
                tracks.append(dict(pos=r["pos"], track_id=tid, s=r["s"], land=r["L"], e=r["E"], family=r.get("fam"),
                                   technique=r.get("tech"), overlap=r.get("ov")))
            cues = [dict(track_id=tid, bar=c[0], beat=c[1], color=c[2], comment=c[3])
                    for tid, v in seed["cues"].items() for c in v["cues"]]
            pid = st.save_plan(playlist_id=playlist_id, name="imported reference plan", profile="kpop",
                               params={"imported": str(Path(path).name)}, summary={"cues": len(cues)},
                               tracks=tracks, cues=cues)
            out["reference_plan_id"] = pid
            if adopt:
                out["ledger"] = _apply.adopt_matching(self.lib, st, pid)
                st.mark_applied(pid, None)
        return out

    # ------------------------------------------------------------------ run sheet & audio preview
    def render_run_sheet(self, plan_id: int, path: Optional[str] = None, title: Optional[str] = None,
                         with_flags: bool = True) -> dict:
        from . import runsheet
        from .audition import _transitions
        plan = self.store.plan(plan_id)
        times = {}
        fs_map = {}
        for t in plan["tracks"]:
            f = self.features(t["track_id"])
            fs_map[t["track_id"]] = f
            times[t["track_id"]] = [float(f.times[j]) for j in f.db]
        flags = {}
        if with_flags:
            flags = {(r["a_id"], r["b_id"]): r["flags"] for r in _transitions(self, plan)}
        page = runsheet.render(plan, times=times, title=title, flags=flags, features=fs_map)
        out = Path(path) if path else self.store.path.parent / "runsheets" / f"plan-{plan_id}.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(page, encoding="utf-8")
        return {"path": str(out), "bytes": len(page)}

    def preview_transition(self, plan_id: int, pos: int, path: Optional[str] = None,
                           hi_fi: bool = True) -> dict:
        """Render a ~20-second audio preview of transition `pos` (1-based) in `plan_id`."""
        from .. import paths as _paths
        from . import audio as _audio
        from .audition import _transitions
        plan = self.store.plan(plan_id)
        rows = _transitions(self, plan)
        tx = next((r for r in rows if int(r["pos"]) == int(pos)), None)
        if tx is None:
            raise ValueError(f"no transition #{pos} in plan {plan_id} (valid: 1..{len(rows)})")
        fa = self.features(tx["a_id"])
        fb = self.features(tx["b_id"])
        # Pull sub-beat vocal pickup if stored on the plan row
        t_out = (plan["tracks"][pos - 1].get("info") or {}).get("out") or {}
        merged = {**tx, "b_pickup_ms": t_out.get("b_pickup_ms", fb.pickup_offset_ms(tx["b_in"]))}
        out = Path(path) if path else (_paths.previews_dir() / f"plan-{plan_id}-tx-{pos}.wav")
        return _audio.render_transition_preview(fa, fb, merged, out, hi_fi=hi_fi)

    def render_set_mix(self, plan_id: int, path: Optional[str] = None, max_solo_bars: int = 24) -> dict:
        """Render a continuous 'Car Test' full-set audio mix + chapter timestamps onto `D:/dj-setbox/previews/`."""
        from . import audio as _audio
        return _audio.render_set_mix(self, plan_id=int(plan_id), out_path=path, max_solo_bars=max_solo_bars)

    def render_stem_edits(self, plan_id: int, mode: str = "option_c", stem_quality: str = "pro",
                          out_dir: Optional[str] = None) -> dict:
        """Render Option C pre-baked stem-cut playlist tracks (`.flac` + `rekordbox_edits.xml`) onto `D:/dj-setbox/edits/`."""
        from . import edits as _edits
        return _edits.build_plan_stem_edits(self, plan_id=int(plan_id), mode=mode,
                                            stem_quality=stem_quality, out_dir=out_dir)

    def render_wordplay_bridge(self, a_id: str, b_id: str, loop_word: str = "girls", loop_count: int = 5,
                               beat_subdiv: float = 1.0, a_word_start_sec: Optional[float] = None,
                               a_word_end_sec: Optional[float] = None, path: Optional[str] = None,
                               stem_quality: str = "pro") -> dict:
        """Render a surgical DJ Word-Stutter Bridge (`loop_count` repeats of `loop_word` on Track A's isolated
        vocal stem locked to Track B's beat grid, handing directly into Track B's opening hook)."""
        from .. import paths as _paths
        from . import edits as _edits
        fa, fb = self.features(str(a_id)), self.features(str(b_id))
        span = (float(a_word_start_sec), float(a_word_end_sec)) if (a_word_start_sec is not None and a_word_end_sec is not None) else None
        dst = Path(path) if path else (
            _paths.edits_dir() / f"Wordplay_{_edits._slug(fa.title)}_x_{_edits._slug(fb.title)}_{loop_count}x_{_edits._slug(loop_word)}.flac"
        )
        return _edits.render_wordplay_stutter_bridge(
            fa, fb, out_path=dst, loop_word=loop_word, loop_count=loop_count,
            beat_subdiv=beat_subdiv, a_word_span_sec=span, stem_quality=stem_quality, lib=self.lib,
        )

    def ml_status(self) -> dict:
        """Report `D:/dj-setbox` media directories and local GPU / neural model availability."""
        from .. import paths as _paths
        from . import ml as _ml
        return {
            "media_root": str(_paths.media_root()),
            "models_dir": str(_paths.models_dir()),
            "stems_dir": str(_paths.stems_dir()),
            "edits_dir": str(_paths.edits_dir()),
            "previews_dir": str(_paths.previews_dir()),
            "backends": _ml.ml_available(),
        }

    # ------------------------------------------------------------------ Transition Workbench (Board-First GUI)
    def _deck_waveform_25hz(self, f: _features.TrackFeatures) -> dict[str, Any]:
        """Extract 25 Hz (`dt = 0.04s`) peak-preserving Pioneer 3-band RGB (`PWV7`) + 4-stem envelopes."""
        from . import stems as _stems
        dt = 0.04
        n_frames = max(16, int(np.ceil(max(1.0, float(f.length)) / dt)))
        low = mid = high = voc_fb = None

        try:
            c = self.lib.content(f.id)
            d = self.lib._anlz_dir(c)
            if d and (d / "ANLZ0000.2EX").exists():
                tags = _features.raw_tags(d / "ANLZ0000.2EX")
                if "PWV7" in tags:
                    raw = np.frombuffer(tags["PWV7"][1], np.uint8).reshape(-1, 3)
                    # 150 fps -> 25 fps (stride 6, max-pooling so kick transients never vanish)
                    n6 = (len(raw) // 6) * 6
                    if n6 >= 6:
                        pooled = raw[:n6].reshape(-1, 6, 3).max(axis=1).astype(np.float32)
                        p95 = np.maximum(np.percentile(pooled, 96, axis=0), 25.0)
                        norm = np.clip(np.round(pooled / p95[None, :] * 100.0), 0, 100).astype(int)
                        low, mid, high = norm[:, 0].tolist(), norm[:, 1].tolist(), norm[:, 2].tolist()
                        n_frames = len(low)
        except Exception:
            pass

        if low is None:
            # Synthesize 25 Hz from beat matrix `f.beat` (works in synthetic tests & un-analysed files)
            ts = np.arange(n_frames, dtype=float) * dt
            if len(f.times) and len(f.beat) == len(f.times):
                low = np.clip(np.round(np.interp(ts, f.times, f.beat[:, 0]) * 100.0), 0, 100).astype(int).tolist()
                mid = np.clip(np.round(np.interp(ts, f.times, f.beat[:, 1]) * 100.0), 0, 100).astype(int).tolist()
                high = np.clip(np.round(np.interp(ts, f.times, f.beat[:, 2]) * 100.0), 0, 100).astype(int).tolist()
                voc_fb = np.clip(np.round(np.interp(ts, f.times, f.beat[:, 3]) * 100.0), 0, 100).astype(int).tolist()
            else:
                low = mid = high = [0] * n_frames

        stem_env = _stems.load_cached_stem_envelopes(f.id, f.folder_path)
        stems_25hz: Optional[dict[str, list[int]]] = None
        has_stems = _stems.has_cached_stems(f.id, f.folder_path)
        stem_qual = None
        if has_stems and f.folder_path:
            mf = _stems.stem_cache_path(f.id, Path(f.folder_path)) / "meta.json"
            if mf.is_file():
                try:
                    stem_qual = json.loads(mf.read_text(encoding="utf-8")).get("quality", "fast")
                except Exception:
                    stem_qual = "fast"
        if stem_env:
            stems_25hz = {}
            for k in ("vocals", "drums", "bass", "other", "kick"):
                if k in stem_env:
                    arr = np.clip(np.round(np.asarray(stem_env[k], dtype=float) * 100.0), 0, 100).astype(int)
                    stems_25hz[k] = arr.tolist()

        if voc_fb is None and len(f.times) and len(f.beat) == len(f.times):
            ts = np.arange(len(low), dtype=float) * dt
            voc_fb = np.clip(np.round(np.interp(ts, f.times, f.beat[:, 3]) * 100.0), 0, 100).astype(int).tolist()

        return {
            "dt": dt,
            "n_frames": len(low),
            "low": low,
            "mid": mid,
            "high": high,
            "pvdi_vocal": voc_fb or ([0] * len(low)),
            "stems": stems_25hz,
            "has_stems": bool(has_stems),
            "stem_quality": stem_qual,
        }

    def _deck_descriptor(self, f: _features.TrackFeatures, plan_cues: list[dict], loop_bars: int = 4) -> dict[str, Any]:
        from . import audio as _audio
        if not f.deep:
            try:
                _audio.deep_analyze_track(f, store=self.store, fetch_lyrics=False, lib=self.lib)
            except Exception:
                pass
        deep = f.deep or {}
        wave = self._deck_waveform_25hz(f)
        bars = [round(float(f.times[j]), 3) for j in f.db] if len(f.db) else []

        lib_cues = []
        try:
            ledger_ids = {str(r["cue_id"]) for r in self.store.ledger([f.id])}
            for q in self.lib.cues(self.lib.content(f.id)):
                lib_cues.append({
                    "cue_id": str(q.get("cue_id") or ""),
                    "type": q["type"],
                    "slot": q.get("slot"),
                    "sec": round(float(q["position_sec"]), 3),
                    "end_sec": round(float(q["loop_end_sec"]), 3) if q.get("loop_end_sec") else None,
                    "color": q.get("color") or "red",
                    "comment": q.get("comment") or "",
                    "engine_owned": str(q.get("cue_id") or "") in ledger_ids,
                })
        except Exception:
            pass

        # Build active controller Pad layout A..H merging plan roles + custom_pad overrides
        pads: dict[str, dict[str, Any]] = {}
        mem_cues: list[dict[str, Any]] = []
        by_role: dict[str, tuple[float, dict]] = {}
        for q in plan_cues:
            sec = f.time_at(int(round(q["bar"])), int(q.get("beat") or 1))
            if sec is None:
                continue
            sec = max(0.0, sec + float(q.get("offset_ms") or 0.0) / 1000.0)
            mem_cues.append({
                "bar": q["bar"], "beat": q.get("beat", 1), "sec": round(sec, 3),
                "color": q["color"], "comment": q["comment"], "role": q.get("role"),
            })
            if q.get("role"):
                by_role[str(q["role"])] = (sec, q)

        in_s = by_role.get("in_start") or by_role.get("in")
        land_s = by_role.get("in_done") or by_role.get("in")
        out_s = by_role.get("out_start")
        if in_s:
            pads["A"] = {"slot": "A", "sec": round(in_s[0], 3), "end_sec": None, "color": "green",
                         "comment": "MIX IN", "source": "plan"}
        if land_s:
            pads["B"] = {"slot": "B", "sec": round(land_s[0], 3), "end_sec": None, "color": "magenta",
                         "comment": "DROP", "source": "plan"}
        if out_s:
            pads["C"] = {"slot": "C", "sec": round(out_s[0], 3), "end_sec": None, "color": "red",
                         "comment": "MIX OUT", "source": "plan"}
            if land_s and out_s[0] - land_s[0] >= loop_bars * f.bar_sec:
                l0 = max(land_s[0], out_s[0] - loop_bars * f.bar_sec)
                pads["D"] = {"slot": "D", "sec": round(l0, 3), "end_sec": round(out_s[0], 3),
                             "color": "orange", "comment": f"SAFETY {loop_bars}B", "source": "plan"}

        # Overlay non-engine user Hot Cues from master.db if slot free, then overlay explicit Workbench `custom_pads`!
        for lq in lib_cues:
            if lq["type"] == "hot" and lq["slot"] and not lq["engine_owned"] and lq["slot"] not in pads:
                pads[lq["slot"]] = {
                    "slot": lq["slot"], "sec": lq["sec"], "end_sec": lq["end_sec"],
                    "color": lq["color"], "comment": lq["comment"] or "USER PAD", "source": "library",
                }
        for cp in self.store.custom_pads([f.id]).get(f.id, []):
            sl = str(cp["slot"]).upper()
            pads[sl] = {
                "slot": sl, "sec": round(float(cp["position_sec"]), 3),
                "end_sec": round(float(cp["loop_end_sec"]), 3) if cp.get("loop_end_sec") is not None else None,
                "color": cp.get("color") or "cyan", "comment": cp.get("comment") or "BOARD PAD",
                "role": cp.get("role") or "custom_pad", "source": "board_pad",
            }

        ml_beats = deep.get("ml_beats") or {}
        return {
            "id": f.id,
            "title": f.title,
            "artist": f.artist,
            "bpm": round(float(f.bpm), 2),
            "key": f.key,
            "camelot": f.camelot,
            "length": round(float(f.length), 2),
            "n_bars": f.n_bars,
            "beat_sec": round(float(f.beat_sec), 4),
            "bar_sec": round(float(f.bar_sec), 4),
            "groove_type": f.groove_type,
            "is_local": _audio.is_local_audio(f.folder_path),
            "bars": bars,
            "phrases": f.phrases,
            "edm_sections": f.edm_sections,
            "waveform": wave,
            "lyric_lines": (deep.get("lyric_lines") or [])[:160],
            "lyric_words": (deep.get("lyric_words") or [])[:900],
            "hook_words": deep.get("hook_words") or [],
            "lyric_source": deep.get("lyric_source"),
            "ml_grid_fix": ml_beats.get("suggested_grid_fix", 0),
            "ml_phase_conf": ml_beats.get("phase_confidence", 0.0),
            "memory_cues": mem_cues,
            "pads": pads,
            "library_cues": lib_cues,
        }

    def workbench_pair(self, a_id: Optional[str] = None, b_id: Optional[str] = None,
                       plan_id: Optional[int] = None, pos: Optional[int] = None,
                       profile: str = "festival_edm") -> dict[str, Any]:
        """Full Dual-Deck Transition Workbench payload for `(a_id, b_id)` or `(plan_id, pos)`."""
        from . import audio as _audio, edits as _edits, ml as _ml
        from .audition import _transitions
        from .techniques import TECHNIQUES, deck_steps

        plan_cues_a: list[dict] = []
        plan_cues_b: list[dict] = []
        if plan_id is not None and pos is not None:
            plan = self.store.plan(int(plan_id))
            profile = plan.get("profile") or profile
            prof = _profiles.load(profile)
            rows = _transitions(self, plan)
            row = next((r for r in rows if int(r["pos"]) == int(pos)), None)
            if row is None:
                raise ValueError(f"no transition #{pos} in plan {plan_id}")
            fa = self.features(row["a_id"])
            fb = self.features(row["b_id"])
            plan_cues_a = [q for q in plan["cues"] if str(q["track_id"]) == fa.id]
            plan_cues_b = [q for q in plan["cues"] if str(q["track_id"]) == fb.id]
            t_out = (plan["tracks"][int(pos) - 1].get("info") or {}).get("out") or {}
            b_pick = int(round(t_out.get("b_pickup_ms", fb.pickup_offset_ms(row["b_in"]))))
            tx_row = {**row, "b_pickup_ms": b_pick}
        else:
            if not a_id or not b_id:
                raise ValueError("provide either (a_id, b_id) or (plan_id, pos)")
            prof = _profiles.load(profile)
            fa, fb = self.features(str(a_id)), self.features(str(b_id))
            inp = self.inputs([fa.id, fb.id], respect_cues=True)
            sub = _planner.plan([fa, fb], inp, prof)
            tr0 = sub["transitions"][0]
            plan_cues_a = [q for q in sub["cues"] if str(q["track_id"]) == fa.id]
            plan_cues_b = [q for q in sub["cues"] if str(q["track_id"]) == fb.id]
            tx_row = {
                "pos": 1, "a_id": fa.id, "b_id": fb.id, "a_title": fa.title, "b_title": fb.title,
                "family": tr0["family"], "technique": tr0["technique"], "overlap": tr0.get("overlap") or 0,
                "out_start": tr0.get("out_start") or max(1, tr0["out_done"] - 8),
                "out_done": tr0["out_done"], "b_in": tr0["b_in"], "b_land": tr0["b_land"],
                "b_pickup_ms": int(round(tr0.get("b_pickup_ms") or fb.pickup_offset_ms(tr0["b_in"]))),
                "risk": 0.0, "flags": [],
            }

        loop_bars = int((prof.get("deck_aids") or {}).get("safety_loop_bars") or 4)
        deck_a = self._deck_descriptor(fa, plan_cues_a, loop_bars=loop_bars)
        deck_b = self._deck_descriptor(fb, plan_cues_b, loop_bars=loop_bars)

        wp_rich = _audio.find_wordplay_pairs_rich([fa, fb])
        wp_hit = next((w for w in wp_rich if w["a_id"] == fa.id and w["b_id"] == fb.id), None)
        if wp_hit:
            wp_hit = {**wp_hit, "exact_hooks": wp_hit.get("shared_words") or []}
        wp_map = {(fa.id, fb.id): ((wp_hit.get("shared_words") or []) + (wp_hit.get("phonetic_rhymes") or []))} if wp_hit else {}

        stem_prefs = self.store.stem_intro_prefs()
        edit_dec = _edits.classify_transition_edit(fa, fb, tx_row, prof, wordplay_pairs=wp_map,
                                                   mode="board_first", stem_prefs=stem_prefs)
        mash = _ml.score_stem_mashability(
            fa, fb, int(tx_row["out_start"]), int(tx_row["out_done"]),
            int(tx_row["b_in"]), max(int(tx_row["b_in"]) + 1, int(tx_row["b_land"])),
        )
        ov_bars = int(tx_row.get("overlap") or 8)
        a_voc = round(float(fa.sustained_vocal_win(max(1, int(tx_row["out_done"]) - ov_bars), int(tx_row["out_done"]))), 1)
        b_voc = round(float(fb.sustained_vocal_win(int(tx_row["b_in"]), max(int(tx_row["b_in"]) + 1, int(tx_row["b_land"])))), 1)
        b_bass = round(float(fb.win(int(tx_row["b_in"]), max(int(tx_row["b_in"]) + 1, int(tx_row["b_land"])), _features.ROW_BASS)) * 100.0, 1)
        b_kick = round(float(fb.kick_win(int(tx_row["b_in"]), max(int(tx_row["b_in"]) + 1, int(tx_row["b_land"])))) * 100.0, 1)

        steps = deck_steps(
            str(tx_row["technique"]), str(tx_row["family"]), int(tx_row.get("overlap") or 8),
            fa.title or fa.id, fb.title or fb.id,
            int(tx_row["out_start"]), int(tx_row["out_done"]),
            int(tx_row["b_in"]), int(tx_row["b_land"]),
            float(fa.bpm), float(fb.bpm), has_safety_loop=False,
        )

        out_start_sec = round(fa.time_at(int(tx_row["out_start"])) or 0.0, 3)
        out_done_sec = round(fa.time_at(int(tx_row["out_done"])) or fa.length, 3)
        b_in_sec = round(max(0.0, (fb.time_at(int(tx_row["b_in"])) or 0.0) + tx_row["b_pickup_ms"] / 1000.0), 3)
        b_land_sec = round(fb.time_at(int(tx_row["b_land"])) or 0.0, 3)

        return {
            "plan_id": plan_id,
            "pos": tx_row["pos"],
            "profile": profile,
            "deck_a": deck_a,
            "deck_b": deck_b,
            "transition": {
                "family": tx_row["family"],
                "technique": tx_row["technique"],
                "overlap": int(tx_row.get("overlap") or 0),
                "out_start_bar": int(tx_row["out_start"]),
                "out_done_bar": int(tx_row["out_done"]),
                "b_in_bar": int(tx_row["b_in"]),
                "b_land_bar": int(tx_row["b_land"]),
                "out_start_sec": out_start_sec,
                "out_done_sec": out_done_sec,
                "b_in_sec": b_in_sec,
                "b_land_sec": b_land_sec,
                "b_pickup_ms": int(tx_row["b_pickup_ms"]),
                "risk": round(float(tx_row.get("risk") or 0.0), 2),
                "flags": [f["message"] if isinstance(f, dict) else str(f) for f in (tx_row.get("flags") or [])],
                "deck_steps": steps,
            },
            "wordplay": wp_hit or {"exact_hooks": [], "phonetic_rhymes": [], "score": 0.0},
            "stem_clash": {
                "a_outro_vocal_pct": a_voc,
                "b_intro_vocal_pct": b_voc,
                "b_intro_bass_pct": b_bass,
                "b_intro_kick_pct": b_kick,
                "harmonic_coherence": round(float(mash["harmonic_coherence"]) * 100.0, 1),
                "percussive_coherence": round(float(mash["percussive_coherence"]) * 100.0, 1),
                "mash_source": mash["source"],
                "recommendation": edit_dec,
                "b_stem_pref": (stem_prefs.get(fb.id) or {}).get("mode", "auto"),
                "b_strip_stems": (stem_prefs.get(fb.id) or {}).get("strip_stems", edit_dec.get("strip_stems") or ["drums", "bass"]),
            },
            "techniques_catalog": [
                {"key": k, "name": t.name, "family": t.family, "difficulty": t.difficulty, "how": t.how}
                for k, t in TECHNIQUES.items()
            ],
        }

    def workbench_word_loop(self, a_id: str, b_id: str, loop_word: str = "girls",
                            target_exit_sec: Optional[float] = None, b_beat1_sec: Optional[float] = None,
                            loop_beats: float = 1.0, tempo_source: str = "b",
                            stem_quality: str = "fast", save_pads: bool = True) -> dict[str, Any]:
        """Detect & optionally pin a controller Saved Word Loop (`Pad E` on A + pickup `Pad A` on B)."""
        from . import edits as _edits
        fa, fb = self.features(str(a_id)), self.features(str(b_id))
        res = _edits.detect_board_word_loop(
            fa, fb, loop_word=loop_word, target_exit_sec=target_exit_sec,
            b_beat1_sec=b_beat1_sec, loop_beats=loop_beats, tempo_source=tempo_source,
            stem_quality=stem_quality,
        )
        if save_pads:
            self.store.set_custom_pad(
                fa.id, "E", res["loop_start_sec"], res["loop_end_sec"],
                color="cyan", comment=f"WORD LOOP: '{loop_word}' -> {(fb.title or fb.id)[:14]}",
                role="word_loop",
            )
            self.store.set_custom_pad(
                fb.id, "A", res["b_cue_sec"], None,
                color="green", comment=f"MIX IN ('{loop_word}' -{int(round(res['b_pickup_ms']))}ms)",
                role="pad_a",
            )
        return res

    def workbench_simulate_board(self, a_id: str, b_id: str, params: dict[str, Any]) -> dict[str, Any]:
        """Render an authentic live-controller audition `.wav` onto `D:/dj-setbox/previews/`."""
        from .. import paths as _paths
        from . import edits as _edits
        fa, fb = self.features(str(a_id)), self.features(str(b_id))
        out = _paths.previews_dir() / f"wb_sim_{fa.id}_{fb.id}.wav"
        return _edits.simulate_board_transition_wav(
            fa, fb, out,
            mode=str(params.get("mode") or "word_loop"),
            loop_start_sec=params.get("loop_start_sec"),
            loop_end_sec=params.get("loop_end_sec"),
            loop_repeats=int(params.get("loop_repeats") or 5),
            a_cut_sec=params.get("a_cut_sec"),
            b_cue_sec=params.get("b_cue_sec"),
            overlap_sec=float(params.get("overlap_sec") or 0.0),
            a_low_cut=bool(params.get("a_low_cut", False)),
            b_clean_intro=bool(params.get("b_clean_intro", False)),
            strip_stems=tuple(params.get("strip_stems") or ("drums", "bass")),
        )

    def workbench_pin_transition(self, body: dict[str, Any]) -> dict[str, Any]:
        """Persist nudged bars, technique, custom controller pads, and Stem-Clean Intro prefs."""
        a_id = str(body["a_id"])
        b_id = str(body["b_id"])
        plan_id = body.get("plan_id")
        pos = body.get("pos")

        if body.get("out_done_bar") is not None:
            self.store.set_exit_pin(a_id, int(body["out_done_bar"]), note="workbench")
        if body.get("b_in_bar") is not None:
            self.store.set_entry_pin(b_id, float(body["b_in_bar"]), note="workbench")
        if body.get("b_land_bar") is not None:
            self.store.set_landing(b_id, int(body["b_land_bar"]), source="ear", note="workbench")
        if body.get("family") or body.get("technique"):
            self.store.set_pair_pin(a_id, b_id, family=body.get("family"), technique=body.get("technique"),
                                    note="workbench", strict=True)
        if body.get("b_stem_pref") in ("auto", "force_clean", "original"):
            self.store.set_stem_intro_pref(b_id, str(body["b_stem_pref"]),
                                           strip_stems=body.get("b_strip_stems") or ["drums", "bass"])

        for pad in (body.get("pads_a") or []):
            if pad.get("delete"):
                self.store.delete_custom_pad(a_id, pad["slot"])
            else:
                self.store.set_custom_pad(a_id, pad["slot"], float(pad["sec"]), pad.get("end_sec"),
                                          color=pad.get("color") or "cyan", comment=pad.get("comment") or "BOARD PAD")
        for pad in (body.get("pads_b") or []):
            if pad.get("delete"):
                self.store.delete_custom_pad(b_id, pad["slot"])
            else:
                self.store.set_custom_pad(b_id, pad["slot"], float(pad["sec"]), pad.get("end_sec"),
                                          color=pad.get("color") or "green", comment=pad.get("comment") or "BOARD PAD")

        if plan_id is not None and pos is not None:
            self.store.update_plan_transition(
                int(plan_id), int(pos),
                a_e=body.get("out_done_bar"),
                b_s=body.get("b_in_bar"),
                b_land=body.get("b_land_bar"),
                family=body.get("family"),
                technique=body.get("technique"),
                overlap=body.get("overlap"),
                b_pickup_ms=body.get("b_pickup_ms"),
                a_out_start=body.get("out_start_bar"),
            )
        return self.workbench_pair(a_id=a_id, b_id=b_id, plan_id=plan_id, pos=pos,
                                   profile=str(body.get("profile") or "festival_edm"))

    # ------------------------------------------------------------------ audition (phase 2)
    def audition_queue(self, plan_id: int, limit: Optional[int] = None) -> dict:
        from . import audition
        return audition.audition_queue(self, plan_id, limit)

    def stage_audition(self, plan_id: int, pairs: Optional[list] = None, limit: int = 10,
                       playlist_name: str = "Audition", dry_run: bool = True) -> dict:
        from . import audition
        return audition.stage_audition(self, plan_id, pairs, limit, playlist_name, dry_run)

    def collect_ratings(self, plan_id: int) -> dict:
        from . import audition
        return audition.collect_ratings(self, plan_id)

    def import_ratings(self, payload: str | dict) -> dict:
        from . import audition
        return audition.import_ratings(self, payload)

    # ------------------------------------------------------------------ optimizer (phase 3)
    def crate(self, playlist_id: str) -> list[dict]:
        """Playlist tracks with display names (stored names first, then a readable fallback for encrypted titles)."""
        names = self.store.names()
        out = []
        for r in self.lib.playlist_tracks(str(playlist_id)):
            tid = str(r["id"])
            title, artist = _features.display_name(r["title"], r["artist"], r["file"])
            if tid in names:
                title = names[tid]["title"] or title
                artist = names[tid]["artist"] if names[tid]["artist"] is not None else artist
            out.append({"id": tid, "title": title, "artist": artist, "bpm": r["bpm"], "genre": r["genre"],
                        "camelot": r["camelot"], "comment": r["comment"],
                        "encrypted": (r["title"] or "").startswith(_features.ENCRYPTED_PREFIX) and tid not in names})
        return out

    def optimize_set(self, playlist_id: Optional[str] = None, crate_ids: Optional[list[str]] = None,
                     constraints: Optional[dict] = None, profile: Optional[str] = None, keep_order: bool = False,
                     free_landings: bool = False, respect_exit_pins: bool = True, iters: Optional[int] = None,
                     seed: int = 7, save: bool = True, name: Optional[str] = None,
                     respect_cues: bool = False) -> dict:
        """Choose order (unless keep_order) and every landing/exit, then build the full plan."""
        from . import constraints as _cons
        from . import optimizer as _opt
        constraints = dict(constraints or {})
        profile = profile or constraints.get("profile") or "kpop"
        prof = _profiles.load(profile)
        crate = self.crate(playlist_id) if playlist_id else [
            {"id": str(t), **{k: v for k, v in self.lib.track_summary(self.lib.content(t)).items() if k != "id"}}
            for t in (crate_ids or [])]
        ids = [c["id"] for c in crate]
        fs = {f.id: f for f in self.features_many(ids)}
        cons = _cons.to_order_constraints(constraints, crate, prof["play"]["target_sec"]) if constraints else _opt.OrderConstraints()
        inp0 = self.inputs(ids, respect_cues=respect_cues)
        if keep_order:
            order = [i for i in ids if i not in cons.exclude]
            ores = {"order": order, "cost": None, "violations": []}
        else:
            ores = _opt.optimize_order(list(fs.values()), prof, cons, landings=inp0.landings, iters=iters, seed=seed)
            order = ores["order"]
        inp = self.inputs(order, respect_cues=respect_cues)
        if free_landings:
            inp.hints.update({k: v for k, v in inp.landings.items()
                              if (self.store.landings().get(k) or {}).get("source") != "ear"})
            inp.landings = {k: v for k, v in inp.landings.items()
                            if (self.store.landings().get(k) or {}).get("source") == "ear"}
        extra = self._model_cost(profile)
        flist = [fs[t] for t in order]
        pts = _opt.optimize_points(flist, inp, prof, respect_exit_pins=respect_exit_pins, extra=extra)
        final = _planner.PlanInputs(
            order=order, landings=pts["landings"], hints={}, entry_pins=pts.get("entries") or inp.entry_pins,
            exit_pins=pts["exits"],
            pair_pins={**inp.pair_pins, **{k: {**(inp.pair_pins.get(k) or {}), "family": v}
                                           for k, v in pts["families"].items()}},
            grid_fix=inp.grid_fix, names=inp.names,
        )
        p = _planner.plan(flist, final, prof, extra=extra)
        p["optimizer"] = {"order_cost": ores["cost"], "violations": ores["violations"], "points_cost": pts["cost"],
                          "plan_cost": _planner.plan_cost(flist, p, prof)}
        if save:
            p["plan_id"] = self.store.save_plan(
                playlist_id=playlist_id, name=name or f"optimized {profile}", profile=profile,
                params={"constraints": constraints, "keep_order": keep_order, "free_landings": free_landings},
                summary=p["summary"] | {"optimizer": p["optimizer"], "warnings": p["warnings"]},
                tracks=p["tracks"], cues=p["cues"])
        return p

    def plan_cost(self, plan_id: int) -> float:
        plan = self.store.plan(plan_id)
        fs = self.features_many([t["track_id"] for t in plan["tracks"]])
        return _planner.plan_cost(fs, plan, _profiles.load(plan["profile"]))

    def parse_constraints(self, text: str, playlist_id: str, client_=None) -> dict:
        from . import constraints as _cons
        return _cons.parse(text, self.crate(playlist_id), client_=client_)

    # ------------------------------------------------------------------ learning (phase 4)
    def train(self, profile: str = "kpop", force_active: bool = False) -> dict:
        from . import learn
        return learn.train(self.store, profile, force_active)

    def import_tracklist(self, text: str, profile: str = "kpop", name: str = "", dj: str = "", url: str = "",
                         use_llm: bool = False, playlist_id: Optional[str] = None, client_=None) -> dict:
        from . import tracklist
        if playlist_id:
            library = self.crate(playlist_id)
        else:
            library = [{"id": str(c.ID), "title": c.Title, "artist": c.ArtistName}
                       for c in self.lib.db.get_content().all() if c.Title]
        return tracklist.import_tracklist(self.store, text, library, self.features, _profiles.load(profile), name=name,
                                          dj=dj, url=url, use_llm=use_llm, client_=client_)

    def clean_names(self, playlist_id: str, apply: bool = False, client_=None) -> dict:
        from . import llm
        # titles rekordbox keeps encrypted can't be cleaned by a model; resolve_names handles those
        rows = llm.clean_names([{k: t[k] for k in ("id", "title", "artist", "genre")}
                                for t in self.crate(playlist_id) if not t["encrypted"]], client_=client_)
        if apply:
            for r in rows:
                self.store.set_name(r["id"], r["title"], r["artist"], source="llm")
        return {"tracks": rows, "applied": apply}

    def critique(self, plan_id: int, client_=None) -> str:
        from . import llm
        plan = self.store.plan(plan_id)
        lines = []
        for t in plan["tracks"]:
            f = self.features(t["track_id"])          # metadata from the library + display names, not the plan row
            o = t["info"].get("out") or {}
            play = round((t["e"] - t["s"]) * f.bar_sec) if t["e"] else None
            lines.append(f"{t['pos']}. {f.artist} - {f.title} ({f.bpm:g} BPM, {f.camelot or '?'}, {f.mood or '?'} mood) "
                         f"plays bars {t['s']}-{t['e']} (~{play}s), lands bar {t['land']}"
                         + (f" -> next: {t['technique']} ({t['family']}{', ' + str(t['overlap']) + ' bars' if t['overlap'] else ''})"
                            if t["technique"] else "")
                         + (f"; {o.get('note')}" if o.get("note") else ""))
        return llm.critique_plan("\n".join(lines), client_=client_)

    # ------------------------------------------------------------------ export (phase 5)
    def export_plan(self, plan_id: int, fmt: str = "rekordbox_xml", path: Optional[str] = None) -> dict:
        from .exporters import EXPORTERS, ExportCue, ExportSet, ExportTrack
        if fmt not in EXPORTERS:
            raise ValueError(f"unknown format {fmt!r}; available: {sorted(EXPORTERS)}")
        plan = self.store.plan(plan_id)
        by_track: dict[str, list] = {}
        for q in plan["cues"]:
            by_track.setdefault(q["track_id"], []).append(q)
        tracks = []
        for t in plan["tracks"]:
            c = self.lib.content(t["track_id"]); f = self.features(t["track_id"])
            cues = []
            for q in sorted(by_track.get(t["track_id"], []), key=lambda q: (q["bar"], q["beat"])):
                sec = f.time_at(q["bar"], q["beat"])
                if sec is not None:
                    cues.append(ExportCue(sec, q["color"], q["comment"]))
            tracks.append(ExportTrack(id=f.id, title=t["info"].get("title") or f.title, artist=t["info"].get("artist") or f.artist,
                                      bpm=f.bpm, key=f.key, length_sec=f.length, location=c.FolderPath,
                                      first_beat_sec=float(f.times[0]), cues=cues))
        s = ExportSet(name=plan.get("name") or f"plan {plan_id}", tracks=tracks)
        fname, data = EXPORTERS[fmt](s)
        out = Path(path) if path else self.store.path.parent / "exports" / fname
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        return {"path": str(out), "bytes": len(data), "format": fmt, "warnings": s.warnings}

    # ------------------------------------------------------------------ names
    def resolve_names(self, playlist_id: str, fetch=None, overwrite: bool = False) -> dict:
        """Fetch readable titles for streamed tracks whose rekordbox title is encrypted ($A7:...).

        Uses Spotify's public oEmbed endpoint (title only; no account, no audio). Stored as display
        names in the engine store (source 'oembed'); rekordbox itself is not changed.
        """
        import urllib.parse
        import urllib.request
        from .features import ENCRYPTED_PREFIX, streaming_ref

        def _get(url: str) -> dict:
            with urllib.request.urlopen(url, timeout=10) as r:   # noqa: S310 (fixed https host)
                return json.loads(r.read().decode("utf-8"))
        fetch = fetch or _get
        have = self.store.names()
        done, failed = [], []
        for r in self.lib.playlist_tracks(str(playlist_id)):
            tid = str(r["id"])
            if not (r["title"] or "").startswith(ENCRYPTED_PREFIX) or (tid in have and not overwrite):
                continue
            ref = streaming_ref(r["file"])
            if not ref or ref[0] != "spotify":
                failed.append({"id": tid, "reason": "not a Spotify track"}); continue
            url = "https://open.spotify.com/oembed?url=" + urllib.parse.quote(f"https://open.spotify.com/track/{ref[1]}", safe="")
            try:
                title = fetch(url).get("title")
            except Exception as ex:  # network errors are reported, not raised
                failed.append({"id": tid, "reason": str(ex)[:120]}); continue
            if title:
                artist = r["artist"] if r["artist"] and not r["artist"].startswith(ENCRYPTED_PREFIX) else ""
                self.store.set_name(tid, title, artist, source="oembed")
                done.append({"id": tid, "title": title})
        return {"resolved": done, "failed": failed,
                "note": "Spotify oEmbed returns titles only; add artists with set_display_name if you want them."}
