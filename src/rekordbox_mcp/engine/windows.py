"""Festival play windows. Musical events are quarter-bar positions plus optional fine offsets."""

from __future__ import annotations

import hashlib
import math
import re

from .features import ROW_LOW, ROW_VOCAL, TrackFeatures, find_drops
from .planner import camelot_ok, tempo_gap
from .techniques import TECHNIQUES

ROLES = ("recognition", "build", "payoff", "bridge", "reset", "wildcard")
EVENTS = ("entry", "recognition", "landing", "protected_end", "exit")


def edit_id(f: TrackFeatures) -> str:
    h = hashlib.sha256(f.id.encode())
    for array in (f.times, f.db, f.beat):
        h.update(array.tobytes())
    return h.hexdigest()[:20]


def position(f, bar, shift=0, offset=0):
    """Resolve a musical position against the actual grid, including dynamic tempos."""
    b = float(bar)
    if not math.isfinite(b) or not (b * 4).is_integer() or not 1 <= b <= f.n_bars:
        raise ValueError(f"{f.title}: bar {bar} must be on a beat inside the track")
    idx = int(f.db[int(b) - 1]) + int((b % 1) * 4) + shift
    if not 0 <= idx < len(f.times):
        raise ValueError(f"{f.title}: shifted bar {bar} outside the grid")
    t = float(f.times[idx]) + offset
    if not math.isfinite(t) or t < 0 or (f.length and t > f.length):
        raise ValueError(f"{f.title}: invalid time for bar {bar}")
    return round(t, 4)


def kind_from_genre(genre):
    g = re.sub("[^a-z]", "", (genre or "").lower())
    if "kpop" in g:
        return "kpop"
    if any(
        x in g for x in ("edm", "house", "trance", "dubstep", "electro", "bigroom", "dance", "techno", "drumandbass")
    ):
        return "edm"
    return "unknown"


def drops(f):
    """Score sustained impact separately from novelty. Keep withdrawals for exit selection."""
    candidates = {d["bar"]: d for d in find_drops(f, top=f.n_bars, min_bar=2)}
    for p in f.phrases:
        if p.get("start") and p["name"].lower().startswith(("chorus", "drop")):
            b = round(p["start"])
            if 1 <= b < f.n_bars:
                candidates.setdefault(b, dict(bar=b, time=f.time_at(b), notes=[], phrase=p["name"]))
    result = []
    for b, d in candidates.items():
        up = f.bass_up(b)
        sustain = f.energy(b, b + 8) / 2
        build = f.energy(max(1, b - 8), b) / 2 if b > 1 else 0
        phrase = (d.get("phrase") or "").lower()
        if up < -0.12 or f.is_break(b) or phrase.startswith(("outro", "down", "break")):
            kind = "withdrawal"
        elif phrase.startswith(("chorus", "drop")) or (up > 0.12 and sustain > 0.38):
            kind = "drop"
        else:
            kind = "change"
        impact = 2 * sustain + max(0, up) + 0.25 * min(2, float(f.strength[b]))
        result.append(
            dict(
                bar=b,
                time=d["time"],
                kind=kind,
                phrase=d.get("phrase"),
                bass_up=round(up, 3),
                sustained=round(sustain, 3),
                build=round(build, 3),
                impact=round(impact, 3),
                notes=d["notes"],
            )
        )
    return sorted(result, key=lambda d: (d["kind"] != "drop", -d["impact"], d["bar"]))


def signatures(f, pads=()):
    """Candidates only. Band energy cannot establish familiarity or transcribe a lyric."""
    out = []
    for q in pads:
        if q.get("bar") and 1 <= q["bar"] <= f.n_bars:
            out.append(dict(bar=round(q["bar"] * 4) / 4, kind="pad", slot=q.get("slot"), comment=q.get("comment")))
    for p in f.phrases:
        if not p.get("start") or not 1 <= p["start"] <= f.n_bars:
            continue
        b = round(p["start"] * 4) / 4
        i = int(b)
        vocal = f.win(i, i + 4, ROW_VOCAL)
        name = p["name"].lower()
        kind = None
        if name.startswith("chorus"):
            kind = "vocal_hook" if vocal >= 35 else "dance_break"
        elif name.startswith(("intro", "up")) and f.energy(i, i + 4) > 0.35:
            kind = "intro_riff" if name.startswith("intro") else "build"
        elif vocal >= 70 and f.win(i, i + 4, ROW_LOW) < 35:
            kind = "chant"
        if kind:
            out.append(dict(bar=b, kind=kind, phrase=p["name"], vocal_pct=round(vocal)))
    return out


def rank(f, prof, spec=None, pads=(), shift=0):
    """Rank complete plays, allowing a solo build after a cut or a layered build."""
    spec = spec or {}
    defaults, play = prof["festival"], prof["play"]
    allowed = set(EVENTS) | {
        "kind",
        "role",
        "favorite",
        "offsets",
        "use_pad",
        "target_sec",
        "min_sec",
        "max_sec",
        "protect_bars",
        "allow_fakeout",
        "short_warning_sec",
        "min_prep_sec",
        "build_bars",
    }
    if not isinstance(spec, dict) or any(
        type(spec[k]) is not bool for k in ("favorite", "allow_fakeout") if k in spec
    ):
        raise ValueError("Expected window settings with boolean favorite and allow_fakeout")
    if set(spec) - allowed:
        raise ValueError(f"Unknown window settings: {sorted(set(spec) - allowed)}")
    kind = spec.get("kind", "unknown")
    if kind not in ("kpop", "edm", "unknown") or spec.get("role", "bridge") not in ROLES:
        raise ValueError("Invalid kind or role")
    changes = drops(f)
    hits = [d for d in changes if d["kind"] == "drop"]
    sig = signatures(f, pads)
    hooks = {
        round(p["start"] * 4) / 4: math.ceil((p["start"] + p["bars"]) * 4) / 4
        for p in f.phrases
        if p.get("start") and p.get("bars") and p["name"].lower().startswith("chorus")
    }
    offsets = spec.get("offsets", {})
    if (
        not isinstance(offsets, dict)
        or set(offsets) - set(EVENTS)
        or any(not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 1 for v in offsets.values())
    ):
        raise ValueError("Offsets must use event names and stay within one second")
    for k in EVENTS:
        if k in spec:
            position(f, spec[k], shift, offsets.get(k, 0))
    pad = next((q["bar"] for q in sig if q["kind"] == "pad" and q["slot"] == spec.get("use_pad", "A")), None)
    if spec.get("use_pad") and pad is None:
        raise ValueError(f"{f.title}: requested pad unavailable")
    entry = spec.get("entry", pad if spec.get("use_pad") else None)
    if "entry" not in spec and spec.get("use_pad"):
        q = next(q for q in pads if q.get("slot") == spec["use_pad"])
        # A pad is already on the physical grid and may be slightly early.
        entry = pad - shift / 4
        offsets = {"entry": q["position_sec"] - position(f, entry, shift), **offsets}
    protect = spec.get("protect_bars", play["min_bars_after_landing"])
    minimum = spec.get("min_sec", play["min_sec"])
    maximum = spec.get(
        "max_sec", max(play["max_sec"], defaults["favorite_sec"] + 20) if spec.get("favorite") else play["max_sec"]
    )
    target = spec.get("target_sec", defaults["favorite_sec"] if spec.get("favorite") else play["target_sec"])
    builds = spec.get("build_bars", defaults["build_bars"])
    if not (
        isinstance(builds, list)
        and 0 < minimum <= maximum
        and target > 0
        and isinstance(protect, int)
        and protect > 0
        and all(isinstance(x, int) and x > 0 for x in builds)
    ):
        raise ValueError("Invalid duration or protection settings")
    targets = [spec["landing"]] if "landing" in spec else list(dict.fromkeys([d["bar"] for d in hits] + list(hooks)))
    if not targets:
        targets = [min(9, max(1, f.n_bars - 1))]
    best = hits[0] if hits else None
    options, rejected = [], []
    ends = {d["bar"] for d in changes} | {f.n_bars}
    for land in targets:
        hit = next((d for d in hits if d["bar"] == land), None)
        end = spec.get("protected_end", max(land + protect, hooks.get(land, land)))
        if "protected_end" not in spec and end > f.n_bars and land + protect <= f.n_bars:
            end = f.n_bars
        if end > f.n_bars or end <= land:
            rejected.append(dict(landing=land, reason="protected section does not fit"))
            continue
        if kind == "kpop" and hooks and "landing" not in spec and land not in hooks:
            rejected.append(dict(landing=land, reason="outside labeled chorus"))
            continue
        starts = {land, land - prof["blend"]["overlap_short"], *(land - b for b in builds)}
        starts.update(b for b in hooks if b <= land)
        starts.update(q["bar"] for q in sig if q["kind"] == "intro_riff")
        if pad and pad <= land:
            starts.add(pad)
        if "recognition" in spec:
            starts.add(spec["recognition"])
        exits = ends | {end} | set(range(math.ceil(end), f.n_bars + 1, prof["phrase_bars"]))
        if "exit" in spec:
            exits = {spec["exit"]}
        before = len(options)
        for start in sorted([entry] if entry is not None else starts):
            if start < 1 or start > land or (start - 1) * 4 + shift < 0:
                continue
            rec = spec.get(
                "recognition",
                start
                if start in hooks or start == pad or any(q["bar"] == start and q["kind"] == "intro_riff" for q in sig)
                else land,
            )
            if not start <= rec <= land:
                continue
            run = f.energy(int(start), int(land)) / 2 if start < land else 0
            for leave in sorted(exits):
                if leave < end or leave > f.n_bars or (leave == land):
                    continue
                events = dict(entry=start, recognition=rec, landing=land, protected_end=end, exit=leave)
                try:
                    times = {k: position(f, v, shift, offsets.get(k, 0)) for k, v in events.items()}
                    for k, adjacent in [
                        ("recognition", "entry"),
                        ("recognition", "landing"),
                        ("protected_end", "exit"),
                    ]:
                        if events[k] == events[adjacent] and k not in offsets:
                            times[k] = times[adjacent]
                    if start == land and "landing" not in offsets:
                        times["landing"] = times["entry"]
                        if "recognition" not in offsets:
                            times["recognition"] = times["entry"]
                except ValueError:
                    continue
                if not (
                    times["entry"]
                    <= times["recognition"]
                    <= times["landing"]
                    < times["protected_end"]
                    <= times["exit"]
                ):
                    continue
                dur = round(times["exit"] - times["entry"], 3)
                score = (hit["impact"] if hit else 0) - abs(dur - target) / 24
                score -= max(0, minimum - dur, dur - maximum) / 8
                score += 0.5 * (leave in ends) + 0.6 * (start in hooks) + 0.8 * (start == pad)
                if start < land:
                    score += 0.7 if run > 0.28 or rec == start else -2
                if kind == "edm" and land - start in builds:
                    score += 0.8
                flags = []
                if not hit and land not in hooks:
                    flags.append("unverified_landing")
                if kind == "kpop" and not any(start <= a and b <= leave for a, b in hooks.items()):
                    flags.append("verify_full_chorus")
                    score -= 4
                if dur > maximum or dur < minimum:
                    flags.append("outside_play_range")
                if dur < spec.get("short_warning_sec", defaults["short_warning_sec"]):
                    flags.append("short_play")
                if start < land and run <= 0.28 and rec != start:
                    flags.append("quiet_runup")
                if pad and pad != start:
                    flags.append("check_pad")
                if best and best["bar"] == leave and not spec.get("allow_fakeout"):
                    if "exit" not in spec:
                        continue
                    flags.append("pinned_exit_on_peak")
                if best and start <= best["bar"] and best["bar"] + protect <= leave:
                    score += 2.5
                if best and land == best["bar"]:
                    score += 1
                if kind == "edm" and land == end - protect and leave > end:
                    score -= (leave - end) / 20
                options.append(
                    dict(
                        **events,
                        seconds=times,
                        play_sec=dur,
                        score=round(score, 4),
                        flags=flags,
                        kind=kind,
                        role=spec.get("role", {"kpop": "recognition", "edm": "payoff"}.get(kind, "bridge")),
                    )
                )
        if len(options) == before:
            rejected.append(dict(landing=land, reason="entry, exit or protection conflict"))
    options.sort(key=lambda w: -w["score"])
    return dict(windows=options, rejected=rejected, drops=changes, signatures=sig, warnings=f.warnings)


def select(fs, inp, prof, extra=None, minutes=None):
    """Dynamic program over feasible windows and handoffs. Retain distinct lead-in lengths."""
    layers, evidence = [], []
    for f in fs:
        spec = dict(inp.settings.get(f.id, {}))
        if f.id in inp.landings:
            spec.setdefault("landing", inp.landings[f.id])
        if f.id in inp.exit_pins:
            spec.setdefault("exit", inp.exit_pins[f.id])
        report = rank(f, prof, spec, inp.pads.get(f.id, ()), inp.grid_fix.get(f.id, 0))
        pool = report["windows"]
        if not pool:
            raise ValueError(f"{f.title}: no protected play fits. Check entry, landing, exit and protected_end pins.")
        hint = inp.hints.get(f.id)
        if hint:
            pool = [dict(w, score=w["score"] + 0.65 * (w["landing"] == hint)) for w in pool]
            pool.sort(key=lambda w: -w["score"])
        layer = pool[:8]
        for length in (0, 4, 8, 16, 32):
            alt = next((w for w in pool if w["landing"] - w["entry"] == length), None)
            if alt and alt not in layer:
                layer.append(alt)
        layers.append(layer)
        evidence.append(
            dict(
                alternatives=pool[:3],
                rejected=report["rejected"],
                signatures=report["signatures"],
                drops=report["drops"][:5],
                edit_id=edit_id(f),
            )
        )
    edges = []
    for i, (fa, fb) in enumerate(zip(fs, fs[1:])):
        pin = inp.pair_pins.get((fa.id, fb.id), {})
        forced = pin.get("family")
        if pin.get("technique") and pin.get("strict", True):
            tech = pin["technique"]
            if tech not in TECHNIQUES:
                raise ValueError(f"Unknown technique {tech}")
            family = "blend" if tech in ("filter", "tease", "vocalover", "handoff", "bassswap") else "cut"
            if forced and forced != family:
                raise ValueError("Pinned family and technique disagree")
            forced = family
        choices = []
        for j, a in enumerate(layers[i]):
            for k, b in enumerate(layers[i + 1]):
                for fam in [forced] if forced else ["cut", "blend"]:
                    if fam not in ("cut", "blend"):
                        raise ValueError("Expected cut or blend")
                    ov = b["landing"] - b["entry"] if fam == "blend" else 0
                    cost = 0.0
                    if fam == "blend":
                        if (
                            ov not in (prof["blend"]["overlap_short"], prof["blend"]["overlap_long"])
                            or a["exit"] - ov < a["entry"]
                        ):
                            continue
                        if tempo_gap(fa.bpm, fb.bpm) > prof["tempo"]["blend_max_pct"] / 100:
                            continue
                        av = fa.win(a["exit"] - ov, a["exit"], ROW_VOCAL)
                        bv = fb.win(b["entry"], b["landing"], ROW_VOCAL)
                        if min(av, bv) >= prof["blend"]["vocal_stack_pct"]:
                            continue
                        cost += 1.5 * (not camelot_ok(fa.camelot, fb.camelot)) - prof["blend"]["prefer_blend_bonus"]
                    if b["entry"] < b["landing"] and "quiet_runup" in b["flags"] and fam == "cut":
                        cost += 2
                    if extra:
                        cost += extra(fa, fb, a["landing"], b["landing"], fam, a["exit"], ov)
                    skip = b["seconds"]["landing"] - b["seconds"]["entry"] if ov else 0
                    choices.append((j, k, fam, cost, skip))
        edges.append(choices)

    def solve(weight):
        prev = [(weight * w["play_sec"] - w["score"], w["play_sec"], None, None) for w in layers[0]]
        history = [prev]
        for i, choices in enumerate(edges):
            nxt = [None] * len(layers[i + 1])
            for j, k, fam, cost, skip in choices:
                if prev[j] is None:
                    continue
                b = layers[i + 1][k]
                sec = b["play_sec"] - skip
                score = prev[j][0] + cost - b["score"] + weight * sec
                if nxt[k] is None or score < nxt[k][0]:
                    nxt[k] = (score, prev[j][1] + sec, j, fam)
            if not any(nxt):
                raise ValueError(
                    f"No feasible transition from {fs[i].title} to {fs[i + 1].title}. Check pinned technique or entry."
                )
            history.append(nxt)
            prev = nxt
        idx = min((i for i, v in enumerate(prev) if v), key=lambda i: prev[i][0])
        cost, total = prev[idx][:2]
        result = []
        family = None
        for i in reversed(range(len(fs))):
            w = dict(layers[i][idx], family=family, evidence=evidence[i])
            result.append(w)
            idx, family = history[i][idx][2:]
        return result[::-1], total, cost - weight * total

    best = solve(0)
    if minutes:
        # Vary the marginal time penalty, then keep the closest feasible measured runtime.
        lo, hi = -0.5, 0.5
        for _ in range(14):
            mid = (lo + hi) / 2
            trial = solve(mid)
            if abs(trial[1] - minutes * 60) < abs(best[1] - minutes * 60):
                best = trial
            if trial[1] > minutes * 60:
                lo = mid
            else:
                hi = mid
    return best
