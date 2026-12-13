"""Read-only show analysis, comparisons and rehearsal preparation."""

from __future__ import annotations

import json
import random
import re
from collections import Counter

from . import profiles, qa, windows
from .features import check_grid
from .store import now
from .techniques import TECHNIQUES


def validate(
    fa,
    fb,
    a_entry,
    a_land,
    a_exit,
    b_entry,
    b_land,
    family,
    technique=None,
    protected_end=None,
    profile="kpop_festival",
    offsets=None,
):
    """Assess supplied points, without replacing them with a planner recommendation."""
    if family not in ("cut", "blend"):
        raise ValueError("family must be cut or blend")
    if technique and (
        technique not in TECHNIQUES
        or (technique in ("filter", "tease", "vocalover", "handoff", "bassswap")) != (family == "blend")
    ):
        raise ValueError("Technique does not match transition family")
    offsets = offsets or {}
    events = dict(a_entry=a_entry, a_land=a_land, a_exit=a_exit, b_entry=b_entry, b_land=b_land)
    if set(offsets) - set(events) or any(abs(v) > 1 for v in offsets.values()):
        raise ValueError("Expected offsets in seconds for the supplied points")
    times = {
        k: windows.position(fa if k.startswith("a_") else fb, v, offset=offsets.get(k, 0)) for k, v in events.items()
    }
    if not (times["a_entry"] <= times["a_land"] < times["a_exit"] and times["b_entry"] <= times["b_land"]):
        raise ValueError("Check entry, landing and exit order")
    ov = b_land - b_entry if family == "blend" else 0
    if family == "blend" and (ov < 1 or int(ov) != ov or a_exit - ov < a_entry):
        raise ValueError("Blend needs a positive whole-bar overlap within both plays")
    prof = profiles.load(profile)
    feats = qa.transition_features(fa, fb, a_land, b_land, a_exit, family, int(ov), technique, prof, a_entry)
    flags = qa.flags_for(feats, fa, fb, b_land, prof)

    def warn(code, message):
        flags.append(dict(code=code, weight=3.0, message=message))

    guard = protected_end if protected_end is not None else a_land + prof["play"]["min_bars_after_landing"]
    if protected_end is not None:
        windows.position(fa, protected_end)
        if guard <= a_land:
            raise ValueError("Protection must end after landing")
    if a_exit < guard or (a_exit == guard and offsets.get("a_exit", 0) < 0):
        warn("lost_payoff", f"Wait until bar {guard} to leave")
    hits = [d for d in windows.drops(fa) if d["kind"] == "drop"]
    if hits and hits[0]["bar"] == a_exit:
        warn("exit_on_peak", "Strongest detected drop is the exit. Confirm a deliberate swap.")
    if family == "cut" and b_land > b_entry and fb.energy(int(b_entry), int(b_land)) < 0.55:
        warn("quiet_runup", "Listen for a signature riff or dead air before the landing")
    play = times["a_exit"] - times["a_entry"]
    prep = windows.position(fa, max(a_entry, a_exit - (ov or 8))) - times["a_entry"]
    if prep < prof.get("festival", {}).get("min_prep_sec", 15):
        warn("rushed_load", "Little time to load the next deck")
    if play < prof.get("festival", {}).get("short_warning_sec", 55):
        warn("short_play", "Check that the audience hears the complete hook")
    return dict(
        **events,
        family=family,
        technique=technique,
        overlap=ov,
        seconds=times,
        play_sec=round(play, 2),
        prep_sec=round(prep, 2),
        features=feats,
        flags=flags,
        risk=qa.risk(flags, feats),
        warnings=fa.warnings + fb.warnings,
    )


def ideas(fa, fb, words_a="", words_b="", callback=None):
    """Use title tokens or supplied hook words. Word timing still needs auditioning."""
    prof = profiles.load("kpop_festival")
    a, b = (windows.rank(f, prof)["windows"] for f in (fa, fb))
    if not a or not b:
        raise ValueError("No complete play found. Use validate_transition with explicit points.")

    def words(text):
        return set(re.findall(r"\w{2,}", text.casefold())) - {
            "the",
            "remix",
            "feat",
            "edit",
            "mix",
            "ft",
            "of",
            "and",
            "in",
            "to",
            "ver",
        }

    shared = sorted(words(words_a or fa.title) & words(words_b or fb.title))
    choices = []

    def add(kind, why, x, y, family, tech, leave=None):
        report = validate(
            fa,
            fb,
            x["entry"],
            x["landing"],
            leave or x["exit"],
            y["entry"],
            y["landing"],
            family,
            tech,
            x["protected_end"],
        )
        choices.append(dict(idea=kind, reason=why, validation=report))

    if shared:
        add(
            "wordplay",
            f"Listen for {', '.join(shared)} on both edits. Check the exact pickup.",
            a[0],
            b[0],
            "cut",
            "echo",
        )
    if callback:
        add("callback", f"Reprise {callback} during the outgoing roll. Verify it by ear.", a[0], b[0], "cut", "roll")
    direct = next((w for w in b if w["entry"] == w["landing"]), None)
    if direct:
        add(
            "drop_swap",
            "Cut straight to the incoming impact after the protected section.",
            a[0],
            direct,
            "cut",
            "cut",
        )
        next_peak = next(
            (d for d in windows.drops(fa) if d["kind"] == "drop" and d["bar"] >= a[0]["protected_end"]), None
        )
        if next_peak:
            add(
                "fakeout",
                "Replace a later A drop with B on the expected downbeat.",
                a[0],
                direct,
                "cut",
                "brake",
                next_peak["bar"],
            )
    layer = next((w for w in b if w["landing"] - w["entry"] in (4, 8)), None)
    if layer and a[0]["exit"] - a[0]["entry"] >= 8:
        add(
            "melodic_handoff",
            "Bring in B with lows cut. Listen for melody and lead-vocal conflicts.",
            a[0],
            layer,
            "blend",
            "filter",
        )
    add("solo_build", "Clear A before the incoming motif or build.", a[0], b[0], "cut", "echo")
    return sorted(choices, key=lambda c: c["validation"]["risk"])


def _event(cue):
    text = (cue.get("comment") or "").upper().strip()
    for name, key in [
        ("IN START", "entry"),
        ("IN DONE", "landing"),
        ("OUT DONE", "exit"),
        ("OUT START", "out_start"),
        ("PAYOFF COMPLETE", "protected_end"),
        ("RECOGNITION", "recognition"),
        ("IN:", "direct"),
    ]:
        if text.startswith(name):
            return key
    return None


def audit(engine, playlist_id):
    """Keep the actual cues and ambiguous observations separate from proposed windows."""
    rows = engine.lib.playlist_tracks(playlist_id)
    if not rows:
        raise ValueError("Playlist is empty or missing")
    owners = engine.store.owners({str(r["id"]) for r in rows})
    tracks = []
    settings = engine.store.preferences(playlist_id)
    fs = {}
    for pos, row in enumerate(rows, 1):
        tid = str(row["id"])
        c = engine.lib.content(tid)
        cues = engine.lib.cues(c, engine.lib.analysis(c)["grid"])
        flags = []
        found = {}
        for q in cues:
            q["owners"] = owners.get(str(q["cue_id"]), {})
            q["origin"] = "ledger" if q["owners"] else "untracked"
            event = _event(q)
            if not event or q["type"] != "memory" or q.get("bar") is None:
                continue
            if q["owners"] and f"playlist:{playlist_id}" not in q["owners"]:
                flags.append("other_show_cue")
                continue
            for k in ["entry", "landing"] if event == "direct" else [event]:
                found.setdefault(k, []).append(q)
        actual = {k: round(qs[0]["bar"] * 4) / 4 for k, qs in found.items() if len(qs) == 1}
        times = {k: qs[0]["position_sec"] for k, qs in found.items() if len(qs) == 1}
        if any(len(qs) > 1 for qs in found.values()):
            flags.append("ambiguous_cues")
        if not {"entry", "landing", "exit"} <= actual.keys():
            flags.append("incomplete_cues")
        kind = settings.get(tid, {}).get("kind", windows.kind_from_genre(row.get("genre")))
        t = dict(
            pos=pos,
            track_id=tid,
            song_id=row.get("song_id"),
            title=row.get("title"),
            artist=row.get("artist"),
            kind=kind,
            actual=actual,
            seconds=times,
            cues=cues,
            flags=flags,
        )
        tracks.append(t)
        try:
            f = fs[tid] = engine.features(tid)
        except (ValueError, OSError) as error:
            flags.append("missing_analysis")
            t["warnings"] = [str(error)]
            continue
        hits = [d for d in windows.drops(f) if d["kind"] == "drop"]
        t.update(
            title=f.title,
            artist=f.artist,
            edit_id=windows.edit_id(f),
            bpm=f.bpm,
            camelot=f.camelot,
            strongest=hits[0] if hits else None,
            warnings=f.warnings,
            grid=check_grid(f),
        )
        if t["grid"]["suspicious"]:
            flags.append("grid_suspect")
        if "entry" in actual and "exit" in actual:
            s, e = actual["entry"], actual["exit"]
            t["play_sec"] = round(found["exit"][0]["position_sec"] - found["entry"][0]["position_sec"], 2)
            if t["play_sec"] < 55:
                flags.append("short_play")
            if hits and e == hits[0]["bar"]:
                flags.append("exit_on_peak")
            if kind == "kpop" and not any(
                p["name"].lower().startswith("chorus")
                and p.get("start")
                and p.get("bars")
                and s <= p["start"]
                and p["start"] + p["bars"] <= e
                for p in f.phrases
            ):
                flags.append("verify_full_chorus")
            if any(q.get("slot") == "A" and q.get("bar") and abs(q["bar"] - s) > 0.125 for q in cues):
                flags.append("check_pad")
    for a, b in zip(tracks, tracks[1:]):
        x, y = a["actual"], b["actual"]
        if any("missing_analysis" in t["flags"] or "incomplete_cues" in t["flags"] for t in (a, b)):
            continue
        # An early B entry could also be a solo build. Only infer blend from an explicit label.
        labels = [(q.get("comment") or "").lower() for q in b["cues"] if _event(q) == "entry"]
        if y["entry"] == y["landing"] or any("solo" in label for label in labels):
            family = "cut"
        elif any("under " in label for label in labels):
            family = "blend"
        else:
            a["flags"].append("unknown_overlap")
            continue
        try:
            a["transition"] = validate(
                fs[a["track_id"]],
                fs[b["track_id"]],
                x["entry"],
                x["landing"],
                x["exit"],
                y["entry"],
                y["landing"],
                family,
                protected_end=x.get("protected_end"),
            )
            a["flags"].extend(v["code"] for v in a["transition"]["flags"] if v["code"] not in a["flags"])
        except ValueError as exc:
            a["flags"].append("invalid_points")
            a["warnings"].append(str(exc))
    if [(r["id"], r.get("song_id")) for r in rows] != [
        (r["id"], r.get("song_id")) for r in engine.lib.playlist_tracks(playlist_id)
    ]:
        raise ValueError("Order changed during audit. Retry with stable order.")
    duration = None
    if all(t.get("play_sec", 0) > 0 for t in tracks) and all("transition" in t for t in tracks[:-1]):
        duration = round(
            sum(t["play_sec"] for t in tracks)
            - sum(
                b["seconds"]["landing"] - b["seconds"]["entry"]
                for a, b in zip(tracks, tracks[1:])
                if a["transition"]["family"] == "blend"
            ),
            2,
        )
    data = dict(
        playlist_id=playlist_id,
        taken_at=now(),
        tracks=tracks,
        duration_sec=duration,
        issues=dict(Counter(flag for t in tracks for flag in set(t["flags"]))),
    )
    with engine.store.tx() as conn:
        sid = conn.execute(
            "INSERT INTO set_snapshot(playlist_id,taken_at,data) VALUES (?,?,?)",
            (playlist_id, data["taken_at"], json.dumps(data)),
        ).lastrowid
    return dict(snapshot_id=sid, **data)


def snapshot(store, sid):
    row = store.q1("SELECT data FROM set_snapshot WHERE snapshot_id=?", (sid,))
    if row is None:
        raise ValueError(f"Unknown snapshot {sid}")
    return dict(snapshot_id=sid, **json.loads(row["data"]))


def _index(plan):
    counts = Counter()
    out = {}
    for i, t in enumerate(plan["tracks"]):
        tid = t["track_id"]
        counts[tid] += 1
        points = t.get("actual")
        if points is None:
            w = t["info"].get("window", {})
            points = dict(entry=t["s"], landing=t["land"], exit=t["e"])
            points.update({k: w[k] for k in ("protected_end", "recognition") if k in w})
        nxt = plan["tracks"][i + 1] if i + 1 < len(plan["tracks"]) else None
        cues = t.get("cues", [q for q in plan.get("cues", []) if q["track_id"] == tid])
        out[(tid, counts[tid])] = dict(
            pos=i + 1,
            points=points,
            title=t.get("title") or t.get("info", {}).get("title"),
            edit=t.get("edit_id") or t.get("info", {}).get("window", {}).get("evidence", {}).get("edit_id"),
            cues=[
                [q.get(k) for k in ("bar", "beat", "offset_sec", "position_sec", "slot", "color", "comment")]
                for q in cues
            ],
            family=t.get("family") or t.get("transition", {}).get("family"),
            technique=t.get("technique"),
            next_id=nxt["track_id"] if nxt else None,
            next_entry=(nxt.get("actual", {}).get("entry", nxt.get("s")) if nxt else None),
            next_land=(nxt.get("actual", {}).get("landing", nxt.get("land")) if nxt else None),
            flags=t.get("flags", t.get("info", {}).get("window", {}).get("flags", [])),
        )
    return out


def compare(before, after, seed=7):
    a, b = _index(before), _index(after)
    changes, queue = [], []
    for key in dict.fromkeys([*a, *b]):
        left, right = a.get(key), b.get(key)
        fields = [k for k in left if left[k] != right[k]] if left and right else ["added" if right else "removed"]
        if not fields and not (left and left["flags"] and left["next_id"]):
            continue
        loss = False
        if left and right:
            x, y = left["points"], right["points"]
            if "entry" in y and "exit" in y and "landing" in x:
                loss = not (y["entry"] <= x["landing"] < y["exit"] and y["exit"] >= x.get("protected_end", 0))
        if fields:
            changes.append(
                dict(track_id=key[0], occurrence=key[1], fields=fields, before=left, after=right, lost_payoff=loss)
            )
        if (
            left
            and right
            and (left["next_id"] or right["next_id"])
            and (set(fields) - {"pos", "title"} or left["flags"] or right["flags"])
        ):
            queue.append(
                dict(
                    track_id=key[0],
                    before_pos=left["pos"],
                    after_pos=right["pos"],
                    lost_payoff=loss,
                    reasons=sorted(set(left["flags"] + right["flags"])),
                )
            )
    rng = random.Random(seed)
    rng.shuffle(queue)
    for row in queue:
        row["first"] = rng.choice(["before", "after"])
    return dict(
        changes=changes,
        ab_queue=queue,
        lost_payoffs=sum(c["lost_payoff"] for c in changes),
        before_summary=before.get("summary", before.get("issues")),
        after_summary=after.get("summary", after.get("issues")),
    )


DEFAULT_BLOCKS = [
    ("Opening", 10),
    ("Dance floor", 20),
    ("Festival nostalgia", 15),
    ("Vocal reset", 15),
    ("Main stage", 25),
    ("Surprise", 15),
    ("Peak", 15),
    ("Finale", 5),
]


def blocks(plan, budgets=None):
    """Split at track boundaries nearest cumulative budgets. Never split locked runs."""
    tracks = plan["tracks"]
    totals = [0.0]
    for i, t in enumerate(tracks):
        w = t["info"].get("window", {})
        if not t.get("play_sec"):
            raise ValueError("Plan lacks play times. Replan before building blocks.")
        overlap = 0
        if i and tracks[i - 1]["family"] == "blend":
            overlap = (
                w["seconds"]["landing"] - w["seconds"]["entry"]
                if w
                else (t["land"] - t["s"]) * 240 / (t["info"].get("bpm") or 120)
            )
        totals.append(totals[-1] + t["play_sec"] - overlap)
    if budgets is None:
        budgets = [dict(name=n, minutes=m * totals[-1] / 7200) for n, m in DEFAULT_BLOCKS]
        if len(tracks) < len(budgets):
            budgets = [dict(name="Show", minutes=totals[-1] / 60)]
    if not budgets or any(b.get("minutes", 0) <= 0 or not b.get("name") for b in budgets):
        raise ValueError("Each block needs a name and positive minutes")
    forbidden = set(plan["summary"].get("locked_boundaries", []))
    allowed = [i for i in range(1, len(tracks)) if i not in forbidden]
    if len(allowed) + 1 < len(budgets):
        raise ValueError("Too few unlocked boundaries for requested blocks")
    out = []
    start = target = 0
    for i, b in enumerate(budgets):
        target += 60 * b["minutes"]
        left = len(budgets) - 1 - i
        available = [j for j in allowed if j > start]
        # Leave at least one feasible boundary between each remaining pair of sections.
        candidates = available[: len(available) - left + 1]
        end = min(candidates, key=lambda j: abs(totals[j] - target)) if left else len(tracks)
        members = tracks[start:end]
        sec = round(totals[end] - totals[start], 2)
        out.append(
            dict(
                name=b["name"],
                start=start + 1,
                end=end,
                seconds=sec,
                budget_sec=round(b["minutes"] * 60, 2),
                error_sec=round(sec - b["minutes"] * 60, 2),
                start_sec=round(totals[start], 2),
                tracks=[
                    dict(id=t["track_id"], title=t["info"].get("title"), role=t["info"].get("window", {}).get("role"))
                    for t in members
                ],
                exit_options=[dict(pos=t["pos"], bar=t["e"]) for t in members[-3:] if t["pos"] not in forbidden],
            )
        )
        start = end
    return dict(blocks=out, duration_sec=round(totals[-1], 2))
