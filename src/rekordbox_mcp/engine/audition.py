"""Audition exact transitions. Performance pad colours never count as votes."""

from __future__ import annotations

import datetime as _dt
import json
import hashlib
from .windows import edit_id
from typing import Optional

from . import apply as _apply
from . import profiles as _profiles
from .qa import flags_for, risk, transition_features
from .techniques import deck_steps

NEAR_BARS = 4


def _transitions(engine, plan: dict) -> list[dict]:
    """Per transition of a saved plan: the planned choices plus features, flags and risk."""
    prof = _profiles.load(plan["profile"])
    tr = plan["tracks"]
    fs = {t["track_id"]: engine.features(t["track_id"]) for t in tr}
    fingerprints = {k: edit_id(v) for k, v in fs.items()}
    cues = {}
    for q in plan["cues"]:
        cues.setdefault(q["track_id"], []).append((q["role"], q["bar"], q["beat"], q.get("offset_sec", 0)))
    out = []
    for t, u in zip(tr, tr[1:]):
        fa, fb = fs[t["track_id"]], fs[u["track_id"]]
        ov = t["overlap"] or 0
        feats = transition_features(
            fa, fb, t["land"], u["land"], t["e"], t["family"], ov, t["technique"], prof, t["s"]
        )
        fl = flags_for(feats, fa, fb, u["land"], prof, grids=False)
        for track, f in ((t, fa), (u, fb)):
            w = track["info"].get("window")
            if not w:
                continue
            if w["evidence"]["edit_id"] != fingerprints[f.id]:
                fl.append(
                    dict(
                        code="edit_changed",
                        weight=5.0,
                        message=f"{f.title}: edit or analysis changed. Replan before applying.",
                    )
                )
            for flag in w["flags"]:
                fl.append(dict(code=flag, weight=2.0, message=f"{f.title}: {flag.replace('_', ' ')}"))
        o = ov or 8
        identity = [
            fingerprints[fa.id],
            fingerprints[fb.id],
            t["s"],
            t["land"],
            t["e"],
            u["s"],
            u["land"],
            t["family"],
            t["technique"],
            ov,
            cues.get(fa.id),
            cues.get(fb.id),
        ]
        key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16]
        out.append(
            dict(
                transition_key=key,
                pos=t["pos"],
                a_id=t["track_id"],
                b_id=u["track_id"],
                a_title=fa.title,
                b_title=fb.title,
                family=t["family"],
                technique=t["technique"],
                overlap=ov,
                out_start=(t["info"].get("out") or {}).get("out_start", t["e"] - o),
                out_done=t["e"],
                b_in=u["s"],
                b_land=u["land"],
                bpm_a=fa.bpm,
                bpm_b=fb.bpm,
                features=feats,
                flags=fl,
                risk=risk(fl, feats),
            )
        )
    return out


def audition_queue(engine, plan_id: int, limit: Optional[int] = None, include_rated: bool = False) -> dict:
    plan = engine.store.plan(plan_id)
    rated = {r["transition_key"] for r in engine.store.ratings() if r["transition_key"]}
    rows = _transitions(engine, plan)
    done = sum(r["transition_key"] in rated for r in rows)
    if not include_rated:
        rows = [r for r in rows if r["transition_key"] not in rated]
    rows.sort(key=lambda r: (-r["risk"], r["pos"]))
    if limit:
        rows = rows[:limit]
    return {
        "plan_id": plan_id,
        "already_rated": done,
        "queue": [
            {
                k: r[k]
                for k in (
                    "pos",
                    "transition_key",
                    "a_id",
                    "b_id",
                    "a_title",
                    "b_title",
                    "family",
                    "technique",
                    "risk",
                )
            }
            | {"flags": [f["message"] for f in r["flags"]]}
            for r in rows
        ],
    }


def stage_audition(
    engine,
    plan_id: int,
    pairs: Optional[list] = None,
    limit: int = 10,
    playlist_name: str = "Audition",
    dry_run: bool = True,
) -> dict:
    """Write the cues for the pairs to test and fill the audition playlist (rekordbox must be closed)."""
    plan = engine.store.plan(plan_id)
    rows = _transitions(engine, plan)
    by_pair = {(r["a_id"], r["b_id"]): r for r in rows}
    by_pos = {r["pos"]: r for r in rows}
    if pairs:
        chosen = []
        for p in pairs:
            r = (
                by_pos.get(int(p))
                if isinstance(p, (int, str)) and str(p).isdigit()
                else by_pair.get((str(p[0]), str(p[1])))
            )
            if r is None:
                raise ValueError(f"{p!r} is not a transition in plan {plan_id}")
            chosen.append(r)
    else:
        q = audition_queue(engine, plan_id, limit=limit)["queue"]
        chosen = [by_pair[(x["a_id"], x["b_id"])] for x in q]
    if not chosen:
        return {"dry_run": dry_run, "pairs": 0, "deck_steps": [], "note": "Nothing to audition"}
    tracks = [t for r in chosen for t in (r["a_id"], r["b_id"])]
    steps = [
        {
            "pos": r["pos"],
            "transition_key": r["transition_key"],
            "a": r["a_title"],
            "b": r["b_title"],
            "technique": r["technique"],
            "risk": r["risk"],
            "flags": [f["message"] for f in r["flags"]],
            "steps": deck_steps(
                r["technique"],
                r["family"],
                r["overlap"] or 8,
                r["a_title"],
                r["b_title"],
                r["out_start"],
                r["out_done"],
                r["b_in"],
                r["b_land"],
                r["bpm_a"],
                r["bpm_b"],
            ),
        }
        for r in chosen
    ]
    cue_diff = _apply.diff_plan(engine.lib, engine.store, plan_id, track_ids=sorted(set(tracks)))
    if dry_run:
        return {
            "dry_run": True,
            "pairs": len(chosen),
            "playlist": playlist_name,
            "cue_changes": cue_diff["counts"],
            "deck_steps": steps,
        }
    cues = _apply.apply_plan(engine.lib, engine.store, plan_id, dry_run=False, track_ids=sorted(set(tracks)))
    pl = engine.lib.replace_playlist(playlist_name, tracks, label=f"audition-plan{plan_id}")
    with engine.store.tx() as c:
        c.execute(
            "INSERT INTO audition (plan_id, playlist_id, pairs, staged_at) VALUES (?,?,?,?)",
            (
                plan_id,
                pl["playlist_id"],
                json.dumps([[r["a_id"], r["b_id"]] for r in chosen]),
                _dt.datetime.now().isoformat(timespec="seconds"),
            ),
        )
    return {"dry_run": False, "pairs": len(chosen), "playlist": pl, "cues": cues, "deck_steps": steps}


def record(engine, plan_id, row, works, source, note=None):
    if type(works) is not bool:
        raise ValueError("works must be true or false")
    engine.store.add_rating(
        row["a_id"],
        row["b_id"],
        works,
        source,
        plan_id=plan_id,
        features=row["features"],
        transition_key=row["transition_key"],
        note=note,
    )


def rate(engine, plan_id, pos, works, key, note=None):
    rows = _transitions(engine, engine.store.plan(plan_id))
    if not 1 <= pos <= len(rows) or rows[pos - 1]["transition_key"] != key:
        raise ValueError("Transition changed or missing. Refresh audition_queue.")
    record(engine, plan_id, rows[pos - 1], works, "manual", note)
    return {"rated": pos, "works": works}


def collect_ratings(engine, plan_id: int) -> dict:
    """Only a hot cue explicitly labelled RBMCP <transition_key> YES or NO is a rating."""
    plan = engine.store.plan(plan_id)
    found, conflicts = [], []
    for r in _transitions(engine, plan):
        t = plan["tracks"][r["pos"] - 1]
        f = engine.features(r["a_id"])
        done = t["info"].get("window", {}).get("seconds", {}).get("exit")
        if done is None:
            done = f.time_at(min(round(r["out_done"]), f.n_bars))
        verdicts = set()
        labels = {f"rbmcp {r['transition_key']} yes": True, f"rbmcp {r['transition_key']} no": False}
        for q in engine.lib.cues(engine.lib.content(r["a_id"])):
            label = (q.get("comment") or "").strip().lower()
            if (
                q["type"] == "hot"
                and label in labels
                and done is not None
                and abs(q["position_sec"] - done) <= NEAR_BARS * f.bar_sec
            ):
                verdicts.add(labels[label])
        if len(verdicts) == 1:
            works = verdicts.pop()
            record(engine, plan_id, r, works, "rekordbox")
            found.append(dict(pos=r["pos"], a=r["a_title"], b=r["b_title"], works=works))
        elif verdicts:
            conflicts.append(dict(pos=r["pos"], a=r["a_title"], b=r["b_title"]))
    return dict(plan_id=plan_id, rated=found, conflicts=conflicts)


def import_ratings(engine, payload: str | dict, source="sheet") -> dict:
    """Validate the entire batch against a saved plan before accepting any verdict."""
    d = json.loads(payload) if isinstance(payload, str) else payload
    if not d.get("plan_id"):
        raise ValueError("Ratings require a saved plan_id")
    pid = int(d["plan_id"])
    rows = _transitions(engine, engine.store.plan(pid))
    batch = []
    for item in d.get("ratings", []):
        matches = [
            r
            for r in rows
            if (r["a_id"], r["b_id"]) == (str(item["a"]), str(item["b"]))
            and item.get("transition_key", r["transition_key"]) == r["transition_key"]
        ]
        if len(matches) != 1 or type(item.get("works")) is not bool:
            raise ValueError("Expected a unique transition in this plan and a boolean verdict")
        batch.append((matches[0], item))
    for r, item in batch:
        record(engine, pid, r, item["works"], source, item.get("note"))
    return dict(imported=len(batch), plan_id=pid)
