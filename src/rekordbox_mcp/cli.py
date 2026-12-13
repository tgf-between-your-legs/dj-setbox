"""Command line for the engine: `rbmcp <command>` (same operations as the MCP tools).

Examples:
  rbmcp plan --playlist 123 --profile kpop          plan in the current order, print summary
  rbmcp sheet 4                                     write the run sheet for plan 4
  rbmcp apply 4 --write                             write plan 4's cues (rekordbox closed)
  rbmcp optimize --playlist 123 --constraints c.json
  rbmcp grid --playlist 123                         list tracks whose beat grid looks off
  rbmcp tracklist mix.txt --profile house           learn from a pro mix's tracklist
  rbmcp web                                         local web app on http://127.0.0.1:8765
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _engine():
    from .engine.service import Engine
    return Engine()


def _out(d) -> None:
    from .rbcore import public
    print(json.dumps(public(d), ensure_ascii=False, indent=1, default=str))


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="rbmcp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("plan", help="plan a playlist in its current order")
    s.add_argument("--playlist", required=True); s.add_argument("--profile", default="kpop")
    s.add_argument("--opener"); s.add_argument("--closer"); s.add_argument("--name")
    s.add_argument("--respect-cues", action="store_true", help="lock existing Rekordbox master.db cues as anchors")

    s = sub.add_parser("optimize", help="optimise order and points")
    s.add_argument("--playlist", required=True); s.add_argument("--profile")
    s.add_argument("--constraints", help="JSON file (see parse_constraints schema)")
    s.add_argument("--keep-order", action="store_true"); s.add_argument("--free-landings", action="store_true")
    s.add_argument("--respect-cues", action="store_true", help="lock existing Rekordbox master.db cues as anchors")
    s.add_argument("--iters", type=int); s.add_argument("--name")

    s = sub.add_parser("diff", help="what apply would change"); s.add_argument("plan_id", type=int)
    s.add_argument("--safety-loops", dest="safety_loops", action=argparse.BooleanOptionalAction, default=None)
    s.add_argument("--pads", default=None, choices=["none", "abcd"])
    s = sub.add_parser("apply", help="write a plan's cues (dry run unless --write)")
    s.add_argument("plan_id", type=int); s.add_argument("--write", action="store_true")
    s.add_argument("--safety-loops", dest="safety_loops", action=argparse.BooleanOptionalAction, default=None)
    s.add_argument("--pads", default=None, choices=["none", "abcd"])
    s = sub.add_parser("preview", help="render a 20s .wav preview of transition #pos")
    s.add_argument("plan_id", type=int); s.add_argument("pos", type=int); s.add_argument("--out")
    s = sub.add_parser("deep", help="run Tier-2/3 local audio, neural grid/structure, stems & lyric analysis")
    s.add_argument("--playlist", required=True); s.add_argument("--no-lyrics", action="store_true")
    s.add_argument("--transcribe", action="store_true", help="transcribe missing/remix vocals locally with faster-whisper")
    s.add_argument("--ml", action="store_true", help="run Beat This! + EDMFormer/MuQ neural analysis")
    s.add_argument("--stems", action="store_true", help="run 4-stem separation + vocal-stem forced alignment")
    s.add_argument("--stem-quality", default="fast", choices=["fast", "pro"])
    s = sub.add_parser("stem-edits", help="render board-first or Option C stem-cut .flac playlist edits + Rekordbox XML")
    s.add_argument("plan_id", type=int)
    s.add_argument("--mode", default="board_first", choices=["board_first", "option_c", "option_a", "option_b", "none"])
    s.add_argument("--quality", default="pro", choices=["fast", "pro"]); s.add_argument("--out-dir")
    s = sub.add_parser("wordplay-bridge", help="render a surgical N-hit vocal word-loop bridge between two tracks")
    s.add_argument("a_id"); s.add_argument("b_id"); s.add_argument("--word", default="girls")
    s.add_argument("--count", type=int, default=5); s.add_argument("--subdiv", type=float, default=1.0); s.add_argument("--out")
    s = sub.add_parser("car-test", help="render a continuous 44.1 kHz stereo mix of a saved plan")
    s.add_argument("plan_id", type=int); s.add_argument("--out"); s.add_argument("--max-solo-bars", type=int, default=24)
    sub.add_parser("ml-status", help="check D:/dj-setbox paths and local CUDA / neural model availability")
    s = sub.add_parser("overlay", help="line up 3-band waveform + PVDI vocal + timestamped lyrics for one track")
    s.add_argument("track_id"); s.add_argument("--start", type=int, default=1); s.add_argument("--end", type=int)
    s.add_argument("--subdiv", type=int, default=1); s.add_argument("--transcribe", action="store_true")
    s = sub.add_parser("tx-overlay", help="shared-clock Deck A + Deck B waveform + lyric transition overlay")
    s.add_argument("--plan", type=int); s.add_argument("--pos", type=int)
    s.add_argument("--a"); s.add_argument("--b"); s.add_argument("--profile", default="festival_edm")
    s = sub.add_parser("investigate", help="run alternate discovery lenses on a track's anomalies")
    s.add_argument("track_id"); s.add_argument("--no-transcribe", action="store_true")
    s = sub.add_parser("sheet", help="write the HTML run sheet"); s.add_argument("plan_id", type=int)
    s.add_argument("--out"); s.add_argument("--title")
    s = sub.add_parser("export", help="export a plan"); s.add_argument("plan_id", type=int)
    s.add_argument("--format", default="rekordbox_xml"); s.add_argument("--out")
    s = sub.add_parser("queue", help="audition queue, riskiest first"); s.add_argument("plan_id", type=int)
    s.add_argument("--limit", type=int, default=10)
    s = sub.add_parser("audition", help="stage pairs to audition"); s.add_argument("plan_id", type=int)
    s.add_argument("--limit", type=int, default=10); s.add_argument("--write", action="store_true")
    s = sub.add_parser("collect", help="read green/red rating hot cues"); s.add_argument("plan_id", type=int)
    s = sub.add_parser("train", help="fit transition weights from ratings"); s.add_argument("--profile", default="kpop")
    s = sub.add_parser("tracklist", help="import a tracklist with start times"); s.add_argument("file")
    s.add_argument("--profile", default="kpop"); s.add_argument("--dj", default=""); s.add_argument("--llm", action="store_true")
    s = sub.add_parser("grid", help="flag tracks whose beat grid looks off"); s.add_argument("--playlist", required=True)
    s = sub.add_parser("seed", help="import a seed JSON (landings, pins, reference plan)"); s.add_argument("file")
    s.add_argument("--playlist")
    s = sub.add_parser("plans", help="list saved plans"); s.add_argument("--playlist")
    s = sub.add_parser("names", help="fetch readable titles for encrypted streamed tracks"); s.add_argument("--playlist", required=True)
    sub.add_parser("web", help="run the local web app")

    a = ap.parse_args(argv)
    if a.cmd == "web":
        from .webapp.app import main as web
        web(); return 0
    e = _engine()
    if a.cmd == "plan":
        p = e.plan_set(playlist_id=a.playlist, profile=a.profile, opener=a.opener, closer=a.closer,
                       name=a.name, respect_cues=a.respect_cues)
        _out({"plan_id": p["plan_id"], "summary": p["summary"], "warnings": p["warnings"]})
    elif a.cmd == "optimize":
        cons = json.loads(Path(a.constraints).read_text(encoding="utf-8")) if a.constraints else None
        p = e.optimize_set(playlist_id=a.playlist, constraints=cons, profile=a.profile, keep_order=a.keep_order,
                           free_landings=a.free_landings, iters=a.iters, name=a.name, respect_cues=a.respect_cues)
        _out({"plan_id": p["plan_id"], "summary": p["summary"], "optimizer": p["optimizer"]})
    elif a.cmd == "diff":
        _out(e.diff_plan(a.plan_id, safety_loops=a.safety_loops, pad_mode=a.pads)["counts"])
    elif a.cmd == "apply":
        r = e.apply_plan(a.plan_id, dry_run=not a.write, safety_loops=a.safety_loops, pad_mode=a.pads)
        _out(r["counts"] if not a.write else r)
    elif a.cmd == "preview":
        _out(e.preview_transition(a.plan_id, a.pos, a.out))
    elif a.cmd == "deep":
        _out(e.deep_analyze(playlist_id=a.playlist, fetch_lyrics=False if a.no_lyrics else None,
                            transcribe_missing=a.transcribe, run_ml=a.ml, separate_stems=a.stems,
                            stem_quality=a.stem_quality))
    elif a.cmd == "stem-edits":
        _out(e.render_stem_edits(a.plan_id, mode=a.mode, stem_quality=a.quality, out_dir=a.out_dir))
    elif a.cmd == "wordplay-bridge":
        _out(e.render_wordplay_bridge(a.a_id, a.b_id, loop_word=a.word, loop_count=a.count,
                                      beat_subdiv=a.subdiv, path=a.out))
    elif a.cmd == "car-test":
        _out(e.render_set_mix(a.plan_id, path=a.out, max_solo_bars=a.max_solo_bars))
    elif a.cmd == "ml-status":
        _out(e.ml_status())
    elif a.cmd == "overlay":
        res = e.inspect_track_overlay(a.track_id, start_bar=a.start, end_bar=a.end,
                                      subdiv=a.subdiv, transcribe=a.transcribe)
        print(res["ascii_xray"])
    elif a.cmd == "tx-overlay":
        res = e.inspect_transition_overlay(a_id=a.a, b_id=a.b, plan_id=a.plan, pos=a.pos, profile=a.profile)
        print(res["ascii_overlay"])
        if res.get("alternatives"):
            print("\nAlternate shifts discovered:")
            for alt in res["alternatives"]:
                print(" -", alt["why"])
    elif a.cmd == "investigate":
        _out(e.investigate_track(a.track_id, transcribe_anomalies=not a.no_transcribe))
    elif a.cmd == "sheet":
        _out(e.render_run_sheet(a.plan_id, a.out, a.title))
    elif a.cmd == "export":
        _out(e.export_plan(a.plan_id, a.format, a.out))
    elif a.cmd == "queue":
        _out(e.audition_queue(a.plan_id, a.limit))
    elif a.cmd == "audition":
        _out(e.stage_audition(a.plan_id, limit=a.limit, dry_run=not a.write))
    elif a.cmd == "collect":
        _out(e.collect_ratings(a.plan_id))
    elif a.cmd == "train":
        _out(e.train(a.profile))
    elif a.cmd == "tracklist":
        _out(e.import_tracklist(Path(a.file).read_text(encoding="utf-8"), a.profile, name=Path(a.file).stem,
                                dj=a.dj, use_llm=a.llm))
    elif a.cmd == "grid":
        from .engine.features import check_grid
        rows = []
        for t in e.playlist_ids(a.playlist):
            f = e.features(t); g = check_grid(f)
            if g["suspicious"]:
                rows.append({"id": t, "title": f.title, "offset": g["suggested_beat_offset"],
                             "confidence": g["confidence"], "note": g["note"]})
        _out(rows)
    elif a.cmd == "seed":
        _out(e.import_seed(a.file, a.playlist))
    elif a.cmd == "names":
        _out(e.resolve_names(a.playlist))
    elif a.cmd == "plans":
        _out(e.store.plans(a.playlist))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
