"""Ledger-safe cue writes: diff a plan against the library, then change only what the engine owns.

Rules:
* The engine only ever deletes cues that are in its ledger (cues it wrote or adopted).
  Hot cues and memory cues you set by hand are never touched, whatever their colour or slot.
* Supports beginner-pro deck aids when enabled on the profile (`festival_edm`, etc.) or passed
  explicitly to `diff_plan` / `apply_plan`:
  1. `safety_loops=True`: writes an auto-engaging (`ActiveLoop=1`) orange memory loop `loop_bars` bars
     prior to `OUT START` (falling back to `OUT DONE` if `OUT START` is absent) so rekordbox loops
     cleanly before the transition window if the next track isn't ready.
  2. `pad_mode='abcd'`: writes standardized Hot Cue Pads (`A` green MIX IN, `B` magenta DROP,
     `C` red MIX OUT, `D` orange SAFETY LOOP), automatically shifting to free slots `E..P`
     whenever a hand-set hot cue occupies `A..D`.
* A library cue that already matches a planned cue is adopted into the ledger instead of rewritten.
* Every write is one batch: one PROTECTED backup, one commit, then a verify pass that re-diffs
  and must come back empty.
"""
from __future__ import annotations

from typing import Optional

from .. import rbcore
from . import profiles as _profiles
from .store import Store

POS_TOL = 0.025  # seconds


def _resolve_deck_aids(plan: dict, safety_loops: Optional[bool], pad_mode: Optional[str]) -> tuple[bool, int, str]:
    prof = _profiles.load(plan.get("profile") or "kpop")
    da = prof.get("deck_aids") or {}
    params = plan.get("params") or {}
    sl = safety_loops if safety_loops is not None else params.get("safety_loops", da.get("safety_loops", False))
    pm = (pad_mode if pad_mode is not None else params.get("pad_mode", da.get("pad_mode", "none"))) or "none"
    lbars = int(da.get("safety_loop_bars") or 4)
    return bool(sl), lbars, str(pm).lower()


def _desired(lib: rbcore.Library, plan: dict, ledger_ids: set[str], only: Optional[set[str]] = None,
             safety_loops: bool = False, loop_bars: int = 4, pad_mode: str = "none",
             custom_pads: Optional[dict[str, list[dict]]] = None) -> dict[str, list[dict]]:
    by_track: dict[str, list[dict]] = {}
    grids: dict[str, dict] = {}
    lengths: dict[str, float] = {}
    tracks_by_pos = {t["pos"]: t for t in plan.get("tracks") or []}
    track_by_id = {str(t["track_id"]): t for t in plan.get("tracks") or []}

    def grid_for(tid: str):
        if tid not in grids:
            c = lib.content(tid)
            grids[tid] = lib.analysis(c)["grid"]
            lengths[tid] = float(c.Length or 0)
        return grids[tid]

    # 1) Base memory cues from plan["cues"] (honouring sub-beat vocal pickup offset_ms)
    cues_by_role: dict[str, dict[str, dict]] = {}
    for q in plan["cues"]:
        tid = str(q["track_id"])
        if only is not None and tid not in only:
            continue
        g = grid_for(tid)
        pos = lib.time_at_bar(g, float(q["bar"]), int(q["beat"]))
        pos = max(0.0, pos + float(q.get("offset_ms") or 0) / 1000.0)
        item = dict(
            track_id=tid, type="memory", slot=None, bar=q["bar"], beat=q["beat"],
            color=(q["color"] or "").lower(), comment=q["comment"] or "", role=q.get("role"),
            position_sec=round(pos, 3), loop_end_sec=None, active_loop=False,
        )
        by_track.setdefault(tid, []).append(item)
        if q.get("role"):
            cues_by_role.setdefault(tid, {})[q["role"]] = item

    if not safety_loops and pad_mode == "none":
        return by_track

    # 2) Optional ActiveLoop=1 safety loops & A/B/C/D Hot Cue pads per track
    for tid in list(by_track.keys()):
        g = grid_for(tid)
        t_len = lengths.get(tid) or 0.0
        roles = cues_by_role.get(tid, {})
        in_q = roles.get("in_start") or roles.get("in")
        land_q = roles.get("in_done") or roles.get("in")
        out_start_q = roles.get("out_start")
        out_done_q = roles.get("out_done")
        t_row = track_by_id.get(tid)
        nxt = tracks_by_pos.get((t_row["pos"] + 1) if t_row else -1)
        nxt_title = ((nxt["info"].get("title") or nxt["track_id"])[:16] if nxt else None)

        # Compute clean 4/8-bar safety-loop span ending at OUT START (prior to the transition point)
        loop_start_sec = loop_end_sec = None
        loop_bar = None
        anchor_q = out_start_q or out_done_q
        if anchor_q and land_q:
            n_grid_bars = len(g["_downbeats"])
            end_b = min(int(anchor_q["bar"]), n_grid_bars)
            start_b = max(int(land_q["bar"]), end_b - loop_bars)
            if end_b - int(land_q["bar"]) >= loop_bars and end_b > start_b:
                s0 = lib.time_at_bar(g, float(start_b), int(anchor_q["beat"]))
                s1 = lib.time_at_bar(g, float(end_b), int(anchor_q["beat"]))
                if t_len > 0:
                    s1 = min(t_len, s1)
                if s1 > s0 + 0.25:
                    loop_bar = start_b
                    loop_start_sec, loop_end_sec = round(s0, 3), round(s1, 3)

        if safety_loops and loop_start_sec is not None and loop_end_sec is not None:
            by_track[tid].append(dict(
                track_id=tid, type="memory", slot=None, bar=loop_bar, beat=int(anchor_q["beat"]),
                color="orange", comment=f"SAFETY LOOP: auto {loop_bars} bars (exit net)",
                role="safety_loop", position_sec=loop_start_sec, loop_end_sec=loop_end_sec, active_loop=True,
            ))

        if pad_mode == "abcd":
            have = lib.cues(lib.content(tid))
            foreign_slots = {h["slot"] for h in have if h["type"] == "hot" and str(h["cue_id"]) not in ledger_ids}
            used_slots = set(foreign_slots)
            cut_in = "in" in roles and "in_start" not in roles
            pad_specs = []
            if in_q:
                pad_specs.append(("A", in_q["position_sec"], None, "green",
                                  "MIX IN (cut on drop)" if cut_in else "MIX IN: start here"))
            if land_q and not (cut_in and "B" in used_slots):
                pad_specs.append(("B", land_q["position_sec"], None, "magenta", "DROP"))
            if out_start_q:
                pad_specs.append(("C", out_start_q["position_sec"], None, "red",
                                  f"MIX OUT -> {nxt_title}" if nxt_title else "MIX OUT: last 8 bars"))
            if loop_start_sec is not None and loop_end_sec is not None:
                pad_specs.append(("D", loop_start_sec, loop_end_sec, "orange", f"SAFETY LOOP {loop_bars} bars"))

            for pref, p_sec, e_sec, col, comm in pad_specs:
                slot = pref if pref not in used_slots else next(
                    (s for s in rbcore.HOTCUE_SLOTS[4:] if s not in used_slots), None
                )
                if slot is None:
                    continue
                used_slots.add(slot)
                by_track[tid].append(dict(
                    track_id=tid, type="hot", slot=slot, bar=None, beat=1,
                    color=col, comment=comm, role=f"pad_{pref.lower()}",
                    position_sec=p_sec, loop_end_sec=e_sec, active_loop=False,
                ))

        # 3) Custom board pads (e.g. Saved Word-Loop on Pad E, pickup-adjusted Pad A) from Workbench
        for cp in (custom_pads or {}).get(tid, []):
            pref_slot = str(cp["slot"]).upper()
            # Replace an auto-generated pad on the same slot if the user explicitly pinned that slot!
            by_track[tid] = [x for x in by_track[tid] if not (x["type"] == "hot" and x["slot"] == pref_slot)]
            have_now = lib.cues(lib.content(tid))
            foreign_s = {h["slot"] for h in have_now if h["type"] == "hot" and str(h["cue_id"]) not in ledger_ids}
            slot_use = pref_slot if pref_slot not in foreign_s else next(
                (s for s in rbcore.HOTCUE_SLOTS if s not in foreign_s and all(x.get("slot") != s for x in by_track[tid])),
                None,
            )
            if slot_use is None:
                continue
            c_col = str(cp.get("color") or "cyan").lower()
            if c_col == "aqua":
                c_col = "cyan"
            if c_col not in rbcore.HOTCUE_COLORS:
                c_col = "cyan"
            by_track[tid].append(dict(
                track_id=tid, type="hot", slot=slot_use, bar=None, beat=1,
                color=c_col, comment=cp.get("comment") or "BOARD PAD",
                role=cp.get("role") or f"pad_{slot_use.lower()}",
                position_sec=round(float(cp["position_sec"]), 3),
                loop_end_sec=round(float(cp["loop_end_sec"]), 3) if cp.get("loop_end_sec") is not None else None,
                active_loop=False,
            ))
    return by_track


def _cue_matches(h: dict, d: dict) -> bool:
    if h["type"] != d["type"]:
        return False
    if h["type"] == "hot" and h["slot"] != d["slot"]:
        return False
    if (h["color"] or "").lower() != (d["color"] or "").lower():
        return False
    if (h["comment"] or "") != (d["comment"] or ""):
        return False
    if abs(float(h["position_sec"]) - float(d["position_sec"])) > POS_TOL:
        return False
    h_end, d_end = h.get("loop_end_sec"), d.get("loop_end_sec")
    if (h_end is None) != (d_end is None):
        return False
    if h_end is not None and d_end is not None and abs(float(h_end) - float(d_end)) > POS_TOL:
        return False
    if h["type"] == "memory" and bool(h.get("active_loop")) != bool(d.get("active_loop")):
        return False
    return True


def diff_plan(lib: rbcore.Library, store: Store, plan_id: int, track_ids: Optional[list[str]] = None,
              safety_loops: Optional[bool] = None, pad_mode: Optional[str] = None) -> dict:
    """What apply_plan would do: add / delete / adopt / keep, per track (optionally only some tracks)."""
    plan = store.plan(plan_id)
    for q in plan["cues"]:
        if (q["color"] or "").lower() not in rbcore.MEMORY_COLORS:
            raise ValueError(f"plan {plan_id} has a cue without a valid colour: {q}")
    sl, lbars, pm = _resolve_deck_aids(plan, safety_loops, pad_mode)
    only = {str(t) for t in track_ids} if track_ids else {str(t["track_id"]) for t in plan["tracks"]}
    ledger = {r["cue_id"]: r for r in store.ledger(only)}
    cpads = store.custom_pads(only)
    eff_pm = pm if (pm != "none" or not cpads) else "custom"
    want = _desired(lib, plan, set(ledger.keys()), only=only, safety_loops=sl, loop_bars=lbars,
                    pad_mode=eff_pm, custom_pads=cpads)
    out = {"plan_id": plan_id, "safety_loops": sl, "pad_mode": pm,
           "add": [], "delete": [], "adopt": [], "keep": 0, "foreign": [], "vanished": [],
           "uncoloured_foreign": 0}
    lib_ids: set[str] = set()
    for tid, desired in want.items():
        c = lib.content(tid)
        have = lib.cues(c)
        lib_ids |= {str(h["cue_id"]) for h in have}
        unmatched = list(desired)
        for h in have:
            hid = str(h["cue_id"])
            match = next((d for d in unmatched if _cue_matches(h, d)), None)
            if match is not None:
                unmatched.remove(match)
                if hid in ledger:
                    out["keep"] += 1
                else:
                    out["adopt"].append({
                        "cue_id": hid, "track_id": tid,
                        "position_ms": int(round(h["position_sec"] * 1000)),
                        "out_ms": int(round(h["loop_end_sec"] * 1000)) if h.get("loop_end_sec") else -1,
                        "kind": h["kind"], "slot": h["slot"] if h["type"] == "hot" else None,
                        "active_loop": int(bool(h.get("active_loop"))),
                        "color": h["color"], "comment": h["comment"] or "",
                    })
            elif hid in ledger:
                out["delete"].append({"cue_id": hid, "track_id": tid, "slot": h["slot"], "position": h["position"],
                                      "color": h["color"], "comment": h["comment"]})
            else:
                out["foreign"].append({"cue_id": hid, "track_id": tid, "slot": h["slot"], "position": h["position"],
                                       "color": h["color"], "comment": h["comment"], "created": h["created"]})
                if h["type"] == "memory" and h["color"] is None:
                    out["uncoloured_foreign"] += 1
        for d in unmatched:
            out["add"].append({
                "track_id": tid, "type": d["type"], "slot": d["slot"],
                "bar": d["bar"], "beat": d["beat"], "color": d["color"], "comment": d["comment"],
                "position_sec": d["position_sec"], "loop_end_sec": d["loop_end_sec"],
                "active_loop": d["active_loop"],
            })
    out["vanished"] = [cid for cid in ledger if cid not in lib_ids]
    out["counts"] = {k: len(out[k]) for k in ("add", "delete", "adopt", "foreign", "vanished")} | {"keep": out["keep"]}
    return out


def apply_plan(lib: rbcore.Library, store: Store, plan_id: int, dry_run: bool = True,
               track_ids: Optional[list[str]] = None, safety_loops: Optional[bool] = None,
               pad_mode: Optional[str] = None) -> dict:
    d = diff_plan(lib, store, plan_id, track_ids, safety_loops=safety_loops, pad_mode=pad_mode)
    if dry_run:
        return {"dry_run": True, **d}
    if d["vanished"]:
        store.ledger_mark_deleted(d["vanished"])  # removed by hand in rekordbox: forget them
    if d["adopt"]:
        store.ledger_add([dict(r, plan_id=plan_id) for r in d["adopt"]])
    adds_payload = [{
        "track_id": a["track_id"], "slot": a.get("slot"), "position_sec": a["position_sec"],
        "loop_end_sec": a.get("loop_end_sec"), "active_loop": a.get("active_loop", False),
        "color": a["color"], "comment": a["comment"],
    } for a in d["add"]]
    res = lib.write_cues(adds_payload, [x["cue_id"] for x in d["delete"]], label=f"plan{plan_id}")
    if res["created"]:
        store.ledger_add([dict(r, plan_id=plan_id) for r in res["created"]])
    if res["deleted"]:
        store.ledger_mark_deleted([x["cue_id"] for x in res["deleted"]])
    lib.reopen()
    v = diff_plan(lib, store, plan_id, track_ids, safety_loops=safety_loops, pad_mode=pad_mode)
    ok = not v["add"] and not v["delete"]
    if ok and not track_ids:
        store.mark_applied(plan_id, res["backup"])
    return {
        "dry_run": False, "ok": ok, "backup": res["backup"], "added": len(res["created"]),
        "deleted": len(res["deleted"]), "adopted": len(d["adopt"]), "foreign_untouched": len(d["foreign"]),
        "safety_loops": d["safety_loops"], "pad_mode": d["pad_mode"],
        "verify": v["counts"],
        "rollback": (f"close rekordbox, then copy {res['backup']} (and its -wal if present) over master.db"
                     if res["backup"] else None),
    }


def adopt_matching(lib: rbcore.Library, store: Store, plan_id: int) -> dict:
    """Seed the ledger from cues already in the library that match a plan (no library writes)."""
    d = diff_plan(lib, store, plan_id, safety_loops=False, pad_mode="none")
    if d["adopt"]:
        store.ledger_add([dict(r, plan_id=plan_id) for r in d["adopt"]])
    return {"adopted": len(d["adopt"]), "already_owned": d["keep"], "missing": len(d["add"]),
            "foreign": len(d["foreign"])}


def release_plan_cues(lib: rbcore.Library, store: Store, track_ids: Optional[list[str]] = None,
                      dry_run: bool = True) -> dict:
    """Delete every engine-owned cue on the given tracks (never a hand-set one)."""
    rows = store.ledger(track_ids)
    if dry_run:
        return {"dry_run": True, "would_delete": len(rows)}
    res = lib.write_cues([], [r["cue_id"] for r in rows], label="release")
    store.ledger_mark_deleted([r["cue_id"] for r in rows])
    return {"dry_run": False, "deleted": len(res["deleted"]), "backup": res["backup"]}
