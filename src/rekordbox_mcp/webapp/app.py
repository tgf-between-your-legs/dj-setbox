"""Phase 5: local web app over the same engine (FastAPI + a single-page UI).

Run:  setbox-web                  (or: python -m rekordbox_mcp.webapp.app)
      http://127.0.0.1:8765
Binds to localhost only: it can write to your rekordbox library (with rekordbox closed).
"""
from __future__ import annotations

import io
import os
import threading
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..engine.service import Engine
from ..rbcore import public

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="dj-setbox set planner", version="0.3")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
_lock = threading.RLock()       # one writer at a time; rekordbox's DB is not built for concurrency
_engine: Optional[Engine] = None


def engine() -> Engine:
    global _engine
    if _engine is None:
        with _lock:
            if _engine is None:
                _engine = Engine()
    return _engine


@app.exception_handler(ValueError)
async def _value_error(_, exc: ValueError):
    return JSONResponse({"error": str(exc)}, status_code=400)


@app.exception_handler(RuntimeError)
async def _runtime_error(_, exc: RuntimeError):
    return JSONResponse({"error": str(exc)}, status_code=409)


class PlanReq(BaseModel):
    playlist_id: str
    profile: str = "kpop"
    opener: Optional[str] = None
    closer: Optional[str] = None
    pins: Optional[dict] = None
    name: Optional[str] = None
    respect_cues: bool = False


class OptReq(BaseModel):
    playlist_id: str
    profile: Optional[str] = None
    constraints: Optional[dict] = None
    keep_order: bool = False
    free_landings: bool = False
    iters: Optional[int] = None
    name: Optional[str] = None
    respect_cues: bool = False


class RatingReq(BaseModel):
    a: str
    b: str
    works: bool
    plan_id: Optional[int] = None


def _plan_view(pid: int) -> dict:
    from ..engine.audition import _transitions
    e = engine()
    plan = e.store.plan(pid)
    trans = _transitions(e, plan)
    rated = {(r["a_id"], r["b_id"]): bool(r["verdict"]) for r in e.store.ratings()}
    for t in plan["tracks"]:
        t["info"].pop("out", None)
    return public({**{k: plan[k] for k in ("plan_id", "playlist_id", "name", "profile", "status", "created_at",
                                          "summary", "tracks")},
                   "transitions": [{**{k: r[k] for k in ("pos", "a_id", "b_id", "a_title", "b_title", "family",
                                                          "technique", "overlap", "out_start", "out_done", "b_in",
                                                          "b_land", "risk")},
                                    "flags": [f["message"] for f in r["flags"]],
                                    "rating": rated.get((r["a_id"], r["b_id"]))} for r in trans]})


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health() -> dict:
    e = engine()
    return {
        "ok": True,
        "rekordbox_running": e.lib.rekordbox_running(),
        "engine_db": str(e.store.path),
        "llm": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "ml": e.ml_status(),
    }


@app.get("/api/profiles")
def profiles_() -> dict:
    from ..engine import profiles
    return {p: profiles.load(p)["description"] for p in profiles.available()}


@app.get("/api/playlists")
def playlists() -> list[dict]:
    with _lock:
        e = engine(); e.lib.reopen()
        return [p for p in e.lib.playlists() if p["type"] == "playlist" and p["tracks"]]


@app.get("/api/playlists/{pid}/tracks")
def crate(pid: str) -> list[dict]:
    from ..engine.optimizer import track_energy
    with _lock:
        e = engine(); e.lib.reopen()
        rows = e.crate(pid)
        fs = e.features_many([r["id"] for r in rows])
        en = track_energy(fs, {t: v["bar"] for t, v in e.store.landings().items()})
        for r in rows:
            r["energy"] = en.get(r["id"])
        return public(rows)


@app.get("/api/plans")
def plans(playlist_id: Optional[str] = None) -> list[dict]:
    return engine().store.plans(playlist_id)


@app.post("/api/plan")
def plan(req: PlanReq) -> dict:
    with _lock:
        e = engine(); e.lib.reopen()
        p = e.plan_set(playlist_id=req.playlist_id, profile=req.profile, opener=req.opener, closer=req.closer,
                       pins=req.pins, name=req.name, respect_cues=req.respect_cues)
        return _plan_view(p["plan_id"])


@app.post("/api/optimize")
def optimize(req: OptReq) -> dict:
    with _lock:
        e = engine(); e.lib.reopen()
        p = e.optimize_set(playlist_id=req.playlist_id, constraints=req.constraints, profile=req.profile,
                           keep_order=req.keep_order, free_landings=req.free_landings, iters=req.iters,
                           name=req.name, respect_cues=req.respect_cues)
        return _plan_view(p["plan_id"]) | {"optimizer": public(p["optimizer"])}


@app.get("/api/plans/{pid}")
def get_plan(pid: int) -> dict:
    with _lock:
        return _plan_view(pid)


@app.get("/api/plans/{pid}/runsheet", response_class=HTMLResponse)
def runsheet(pid: int) -> str:
    with _lock:
        r = engine().render_run_sheet(pid)
        return Path(r["path"]).read_text(encoding="utf-8")


@app.get("/api/plans/{pid}/diff")
def diff(pid: int, safety_loops: Optional[bool] = None, pad_mode: Optional[str] = None) -> dict:
    with _lock:
        e = engine(); e.lib.reopen()
        d = e.diff_plan(pid, safety_loops=safety_loops, pad_mode=pad_mode)
        return {"counts": d["counts"], "safety_loops": d["safety_loops"], "pad_mode": d["pad_mode"],
                "foreign": d["foreign"][:50], "uncoloured_foreign": d["uncoloured_foreign"]}


@app.post("/api/plans/{pid}/apply")
def apply(pid: int, body: dict = Body(default={"dry_run": True})) -> dict:
    dry_run = bool(body.get("dry_run", True))
    safety_loops = body.get("safety_loops")
    pad_mode = body.get("pad_mode")
    with _lock:
        e = engine(); e.lib.reopen()
        if not dry_run and e.lib.rekordbox_running():
            raise HTTPException(409, "rekordbox is running; close it (File > Exit) before writing")
        r = e.apply_plan(pid, dry_run=dry_run, safety_loops=safety_loops, pad_mode=pad_mode)
        return {"counts": r["counts"], "safety_loops": r["safety_loops"], "pad_mode": r["pad_mode"]} if dry_run else public(r)


@app.get("/api/plans/{pid}/transitions/{pos}/preview")
def preview_transition(pid: int, pos: int) -> Any:
    with _lock:
        r = engine().preview_transition(pid, pos)
        return FileResponse(r["path"], media_type="audio/wav", filename=Path(r["path"]).name,
                            headers={"X-Preview-Mode": str(r.get("mode", ""))})


@app.get("/api/plans/{pid}/transitions/{pos}/overlay")
def transition_overlay(pid: int, pos: int) -> dict:
    from ..engine.audition import _transitions
    from ..engine.runsheet import waveform_overlap_svg
    with _lock:
        e = engine(); e.lib.reopen()
        ov = e.inspect_transition_overlay(plan_id=pid, pos=pos)
        plan = e.store.plan(pid)
        row = next((r for r in _transitions(e, plan) if int(r["pos"]) == int(pos)), None)
        svg = waveform_overlap_svg(e.features(ov["a"]["id"]), e.features(ov["b"]["id"]), row) if row else ""
        return public({**ov, "svg": svg})


@app.get("/api/tracks/{tid}/overlay")
def track_overlay(tid: str, start_bar: int = 1, end_bar: Optional[int] = None,
                  subdiv: int = 1, transcribe: bool = False) -> dict:
    with _lock:
        e = engine(); e.lib.reopen()
        return public(e.inspect_track_overlay(tid, start_bar=start_bar, end_bar=end_bar,
                                              subdiv=subdiv, transcribe=transcribe))


@app.get("/api/tracks/{tid}/investigate")
def investigate_track(tid: str, transcribe: bool = True) -> dict:
    with _lock:
        e = engine(); e.lib.reopen()
        return public(e.investigate_track(tid, transcribe_anomalies=transcribe))


@app.post("/api/playlists/{pid}/deep")
def deep_analyze(pid: str, body: dict = Body(default={})) -> dict:
    with _lock:
        e = engine(); e.lib.reopen()
        return public(e.deep_analyze(
            playlist_id=pid,
            fetch_lyrics=False if body.get("fetch_lyrics") is False else None,
            transcribe_missing=bool(body.get("transcribe_missing", False)),
            run_ml=bool(body.get("run_ml", False)),
            separate_stems=bool(body.get("separate_stems", False)),
            stem_quality=str(body.get("stem_quality") or "fast"),
            refresh=bool(body.get("refresh", False)),
        ))


# ------------------------------------------------------------------ Transition Workbench Endpoints
@app.get("/api/workbench/pair")
def workbench_pair(a_id: Optional[str] = None, b_id: Optional[str] = None,
                   plan_id: Optional[int] = None, pos: Optional[int] = None,
                   profile: str = "festival_edm") -> dict:
    with _lock:
        e = engine(); e.lib.reopen()
        return public(e.workbench_pair(a_id=a_id, b_id=b_id, plan_id=plan_id, pos=pos, profile=profile))


@app.post("/api/workbench/word-loop")
def workbench_word_loop(body: dict = Body(...)) -> dict:
    with _lock:
        e = engine(); e.lib.reopen()
        return public(e.workbench_word_loop(
            a_id=str(body["a_id"]),
            b_id=str(body["b_id"]),
            loop_word=str(body.get("loop_word") or "girls"),
            target_exit_sec=body.get("target_exit_sec"),
            b_beat1_sec=body.get("b_beat1_sec"),
            loop_beats=float(body.get("loop_beats") or 1.0),
            tempo_source=str(body.get("tempo_source") or "b"),
            stem_quality=str(body.get("stem_quality") or "fast"),
            save_pads=bool(body.get("save_pads", True)),
        ))


@app.post("/api/workbench/simulate")
def workbench_simulate(body: dict = Body(...)) -> dict:
    import time
    with _lock:
        e = engine()
        res = e.workbench_simulate_board(str(body["a_id"]), str(body["b_id"]), body)
        fname = Path(res["path"]).name
        return public({**res, "url": f"/api/workbench/sim-file/{fname}?t={int(time.time() * 1000)}"})


@app.get("/api/workbench/sim-file/{fname}")
def workbench_sim_file(fname: str) -> Any:
    from .. import paths as _paths
    safe_name = Path(fname).name
    target = _paths.previews_dir() / safe_name
    if not target.is_file():
        raise HTTPException(404, f"preview not found: {safe_name}")
    return FileResponse(str(target), media_type="audio/wav", filename=safe_name)


@app.get("/api/tracks/{tid}/audio-window")
def track_audio_window(tid: str, start_sec: float = 0.0, dur_sec: float = 28.0,
                       stem: str = "master") -> Response:
    """Stream an in-memory 16-bit PCM WAV window for zero-latency WebAudio live pad performance."""
    from ..engine import audio as _audio, stems as _stems
    with _lock:
        e = engine()
        f = e.features(str(tid))
    if not _audio.is_local_audio(f.folder_path):
        raise HTTPException(400, f"track {tid} has no local audio file")
    dur_clamped = max(0.5, min(60.0, float(dur_sec)))
    s0 = max(0.0, float(start_sec))
    src_path = Path(f.folder_path)
    if stem in ("vocals", "drums", "bass", "other") and _stems.has_cached_stems(f.id, src_path):
        cdir = _stems.stem_cache_path(f.id, src_path)
        sp = _stems.resolve_stem_file(cdir, stem)
        if sp is not None:
            src_path = sp
    stereo, sr = _stems.decode_stereo(src_path, target_sr=44100, start_sec=s0, duration_sec=dur_clamped)
    pcm = np.clip(np.round(stereo.T * 32767.0), -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return Response(content=buf.getvalue(), media_type="audio/wav",
                    headers={"X-Window-Start-Sec": f"{s0:.3f}"})


@app.post("/api/workbench/pin")
def workbench_pin(body: dict = Body(...)) -> dict:
    with _lock:
        e = engine(); e.lib.reopen()
        return public(e.workbench_pin_transition(body))


@app.post("/api/workbench/stems")
def workbench_stems(body: dict = Body(...)) -> dict:
    from ..engine import audio as _audio, stems as _stems
    with _lock:
        e = engine(); e.lib.reopen()
        tid = str(body["track_id"])
        qual = str(body.get("quality") or "fast")
        f = e.features(tid)
        if not _audio.is_local_audio(f.folder_path):
            raise ValueError(f"track {tid} has no local audio file")
        sep = _stems.separate_track_stems(f.id, Path(f.folder_path), quality=qual,
                                          refresh=bool(body.get("refresh", False)))
        _audio.deep_analyze_track(f, store=e.store, refresh=True, lib=e.lib,
                                  transcribe_missing=bool(body.get("transcribe", True)),
                                  separate_stems=True, stem_quality=qual)
        return public({
            "ok": True,
            "track_id": tid,
            "quality": sep["quality"],
            "waveform": e._deck_waveform_25hz(f),
            "lyric_words": ((f.deep or {}).get("lyric_words") or [])[:900],
            "hook_words": (f.deep or {}).get("hook_words") or [],
        })


@app.post("/api/plans/{pid}/board-pack")
def build_board_pack(pid: int, body: dict = Body(default={})) -> dict:
    with _lock:
        e = engine(); e.lib.reopen()
        mode = str(body.get("mode") or "board_first")
        qual = str(body.get("stem_quality") or "pro")
        manifest = e.render_stem_edits(pid, mode=mode, stem_quality=qual)
        return public({**manifest, "xml_download_url": f"/api/plans/{pid}/board-pack/xml"})


@app.get("/api/plans/{pid}/board-pack/xml")
def download_board_pack_xml(pid: int) -> Any:
    from .. import paths as _paths
    xml_p = _paths.edits_dir() / f"plan-{pid}" / "rekordbox_edits.xml"
    if not xml_p.is_file():
        raise HTTPException(404, "Board pack XML not built yet; click 'Build Board Pack' first.")
    return FileResponse(str(xml_p), media_type="application/xml", filename=f"plan-{pid}-board-pack.xml")


@app.post("/api/plans/{pid}/audition")
def audition(pid: int, body: dict = Body(default={})) -> dict:
    with _lock:
        e = engine(); e.lib.reopen()
        return public(e.stage_audition(pid, body.get("pairs"), int(body.get("limit", 10)),
                                       body.get("playlist_name", "Audition"), bool(body.get("dry_run", True))))


@app.post("/api/plans/{pid}/collect")
def collect(pid: int) -> dict:
    with _lock:
        e = engine(); e.lib.reopen()
        return e.collect_ratings(pid)


@app.post("/api/ratings")
def rate(req: RatingReq) -> dict:
    with _lock:
        e = engine()
        feats = None
        if req.plan_id:
            from ..engine.audition import _transitions
            feats = next((r["features"] for r in _transitions(e, e.store.plan(req.plan_id))
                          if r["a_id"] == req.a and r["b_id"] == req.b), None)
        e.store.add_rating(req.a, req.b, req.works, source="app", plan_id=req.plan_id, features=feats)
        return {"ok": True}


@app.post("/api/train")
def train(profile: str = Body("kpop", embed=True)) -> dict:
    with _lock:
        return engine().train(profile)


@app.post("/api/constraints/parse")
def parse_constraints(text: str = Body(..., embed=True), playlist_id: str = Body(..., embed=True)) -> dict:
    with _lock:
        return engine().parse_constraints(text, playlist_id)


@app.get("/api/plans/{pid}/export/{fmt}")
def export(pid: int, fmt: str) -> Any:
    with _lock:
        r = engine().export_plan(pid, fmt)
        return FileResponse(r["path"], filename=Path(r["path"]).name,
                            headers={"X-Export-Warnings": str(len(r["warnings"]))})


def main() -> None:
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("RBMCP_WEB_PORT", "8765")))


if __name__ == "__main__":
    main()
