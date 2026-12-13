"""Printable run sheet (one self-contained HTML page) for a saved plan.

Shows the BPM + energy arc, technique legend (doubles as a filter), beginner pad/safety-loop guide,
and one card per transition with stacked 3-band RGB + vocal overlap waveform strips, exact cue
bars/times, knob-clock deck steps, QA flags, and Works / Doesn't rating buttons.
"""
from __future__ import annotations

import html
import re
from collections import Counter
from pathlib import Path
from typing import Optional

from .features import ROW_HIGH, ROW_LOW, ROW_MID, ROW_VOCAL, TrackFeatures
from .techniques import TECHNIQUES, deck_steps

TEMPLATE = Path(__file__).parent / "templates" / "runsheet.html"
FAMCLS = {"blend": "fam-blend", "fx": "fam-fx", "cut": "fam-cut"}
e = html.escape


def _mmss(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 60}:{sec % 60:02d}"


def auto_sections(bpms: list[float], min_len: int = 6, jump: float = 18.0) -> list[tuple[int, int, str, str]]:
    """Split the set into parts where the tempo has moved a long way from where the part began."""
    out, start = [], 1
    for i in range(2, len(bpms) + 1):
        if i - start >= min_len and abs(bpms[i - 1] - bpms[start - 1]) > jump:
            out.append((start, i - 1)); start = i
    out.append((start, len(bpms)))
    if len(out) > 1 and out[-1][1] - out[-1][0] + 1 < 3:
        a, _ = out[-2]; out[-2:] = [(a, len(bpms))]
    res = []
    for k, (a, b) in enumerate(out, 1):
        seg = bpms[a - 1:b]
        name = "Opener" if k == 1 else ("Finish" if k == len(out) else f"Part {k}")
        res.append((a, b, name, f"{min(seg):g}-{max(seg):g} BPM"))
    return res


def waveform_overlap_svg(fa: Optional[TrackFeatures], fb: Optional[TrackFeatures], r: dict) -> str:
    """Render a Rekordbox-inspired stacked 3-band (Low=blue, Mid=amber, High=cyan) + Vocal + Timestamped Lyric SVG."""
    if fa is None or fb is None or fa.n_bars < 2 or fb.n_bars < 2:
        return ""
    blend = r["family"] == "blend"
    ov = int(r.get("overlap") or 0)
    out_start = int(r["out_start"])
    out_done = int(r["out_done"])
    b_in = int(r.get("b_in") or r["b_land"])
    b_land = int(r["b_land"])

    pre = 4
    post = 6
    if blend and ov > 0:
        total_slots = pre + ov + post
        a_bars = [out_start - pre + k for k in range(total_slots)]
        b_bars = [b_in - pre + k for k in range(total_slots)]
        cut_slot = pre + ov
        start_slot = pre
    else:
        a_span = min(8, max(4, out_done - out_start))
        b_span = min(12, max(6, (b_land - b_in) + post))
        total_slots = a_span + b_span
        a_bars = [out_done - a_span + k if k < a_span else -1 for k in range(total_slots)]
        b_bars = [b_in + (k - a_span) if k >= a_span else -1 for k in range(total_slots)]
        start_slot = 0
        cut_slot = a_span

    has_lyr = bool(((fa.deep or {}).get("lyric_lines") or (fa.deep or {}).get("lyrics_by_bar"))
                   or ((fb.deep or {}).get("lyric_lines") or (fb.deep or {}).get("lyrics_by_bar")))
    W_svg = 620 if has_lyr else 560
    H_svg = 114 if has_lyr else 74
    pad_x = 6
    bw = (W_svg - 2 * pad_x) / max(1, total_slots)
    a_y0, a_h = (18.0, 34.0) if has_lyr else (4.0, 30.0)
    mid_y = 57.0 if has_lyr else 37.0
    b_y0, b_h = (62.0, 34.0) if has_lyr else (40.0, 30.0)

    def lane_bars(f: TrackFeatures, bar_list: list[int], y0: float, h_lane: float, label_top: bool) -> list[str]:
        parts = []
        for idx, b in enumerate(bar_list):
            if b < 1 or b > f.n_bars:
                continue
            row = f.row(b)
            lo = (row[ROW_LOW] or 0) / 100.0
            mi = (row[ROW_MID] or 0) / 100.0
            hi = (row[ROW_HIGH] or 0) / 100.0
            vo = (row[ROW_VOCAL] or 0) / 100.0
            x = pad_x + idx * bw + 0.6
            w_bar = max(1.2, bw - 1.2)
            if vo >= 0.38:
                parts.append(f'<rect x="{x:.1f}" y="{y0:.1f}" width="{w_bar:.1f}" height="3" fill="#e044a7" opacity="{0.45 + 0.55 * vo:.2f}"/>')
            avail = h_lane - 5.0
            h_lo = avail * 0.48 * lo
            h_mi = avail * 0.32 * mi
            h_hi = avail * 0.20 * hi
            yb = y0 + h_lane
            if h_lo > 0.4:
                parts.append(f'<rect x="{x:.1f}" y="{yb - h_lo:.1f}" width="{w_bar:.1f}" height="{h_lo:.1f}" fill="#2f6bff"/>')
            if h_mi > 0.4:
                parts.append(f'<rect x="{x:.1f}" y="{yb - h_lo - h_mi:.1f}" width="{w_bar:.1f}" height="{h_mi:.1f}" fill="#f59e0b"/>')
            if h_hi > 0.4:
                parts.append(f'<rect x="{x:.1f}" y="{yb - h_lo - h_mi - h_hi:.1f}" width="{w_bar:.1f}" height="{h_hi:.1f}" fill="#38bdf8"/>')
            if has_lyr and idx % 4 == 0:
                ty = y0 + h_lane - 2.0 if label_top else y0 + 8.0
                parts.append(f'<text x="{x + 1:.1f}" y="{ty:.1f}" font-size="7.5" font-family="monospace" fill="currentColor" opacity="0.45">b{b}</text>')
        return parts

    def lyric_ribbons(f: TrackFeatures, bar_list: list[int], y_pill: float) -> tuple[list[str], list[tuple[float, float]]]:
        deep = f.deep or {}
        valid = [(idx, b) for idx, b in enumerate(bar_list) if 1 <= b <= f.n_bars]
        if not valid:
            return [], []
        first_slot, first_bar = valid[0]
        last_slot, last_bar = valid[-1]
        lines = deep.get("lyric_lines") or []
        if not lines and deep.get("lyrics_by_bar"):
            lines = [{"bar_start": float(k), "bar_end": float(k) + 1.5, "text": v, "start": 0.0}
                     for k, v in sorted(deep["lyrics_by_bar"].items(), key=lambda kv: int(kv[0]))]
        pills: list[str] = []
        x_spans: list[tuple[float, float]] = []
        last_x_end = -999.0
        for ln in lines:
            bs = float(ln["bar_start"])
            be = max(bs + 0.45, float(ln["bar_end"]))
            if be < first_bar or bs >= last_bar + 1.0:
                continue
            s0 = max(float(first_slot), first_slot + (bs - first_bar))
            s1 = min(float(last_slot + 1), first_slot + (be - first_bar))
            x0 = pad_x + s0 * bw
            x1 = max(x0 + 22.0, min(W_svg - pad_x, pad_x + s1 * bw))
            if x0 < last_x_end + 2.0:
                x0 = last_x_end + 2.0
            if x1 - x0 < 18.0 or x0 >= W_svg - pad_x - 12:
                continue
            txt = str(ln.get("text") or "").strip()
            if not txt:
                continue
            max_chars = max(4, int((x1 - x0 - 6) / 4.7))
            short = (txt[:max_chars - 1] + "…") if len(txt) > max_chars else txt
            sec_lbl = f" @ {ln['start']:.2f}s" if ln.get("start") else ""
            pills.append(
                f'<g><title>{e(txt)}{sec_lbl} (bar {bs:.1f}–{be:.1f})</title>'
                f'<rect x="{x0:.1f}" y="{y_pill:.1f}" width="{x1 - x0:.1f}" height="12" rx="3" fill="#e044a7" fill-opacity="0.18" stroke="#e044a7" stroke-opacity="0.55" stroke-width="0.8"/>'
                f'<text x="{x0 + 3:.1f}" y="{y_pill + 9.0:.1f}" font-size="8.2" font-family="ui-monospace,monospace" fill="currentColor">{e(short)}</text></g>'
            )
            x_spans.append((x0, x1))
            last_x_end = x1
        return pills, x_spans

    els = [f'<svg class="wf" viewBox="0 0 {W_svg} {H_svg}" role="img" aria-label="3-band waveform + timestamped lyric overlay: blue=bass, amber=mid, cyan=high, pink=lyrics/vocal">']
    els.append(f'<line x1="{pad_x}" x2="{W_svg - pad_x}" y1="{mid_y:.1f}" y2="{mid_y:.1f}" stroke="currentColor" stroke-opacity="0.18"/>')
    els.extend(lane_bars(fa, a_bars, a_y0, a_h, True))
    els.extend(lane_bars(fb, b_bars, b_y0, b_h, False))
    if has_lyr:
        pa_pills, xa = lyric_ribbons(fa, a_bars, 3.0)
        pb_pills, xb = lyric_ribbons(fb, b_bars, 99.0)
        # Highlight simultaneous lyric overlap regions in blends
        if blend:
            for a0, a1 in xa:
                for b0_x, b1_x in xb:
                    ov0, ov1 = max(a0, b0_x), min(a1, b1_x)
                    if ov1 - ov0 >= 8.0:
                        els.append(f'<rect x="{ov0:.1f}" y="2" width="{ov1 - ov0:.1f}" height="{H_svg - 4}" fill="#cf2d47" fill-opacity="0.11"/>')
        els.extend(pa_pills)
        els.extend(pb_pills)
    if blend and ov > 0:
        xs = pad_x + start_slot * bw
        xc = pad_x + cut_slot * bw
        els.append(f'<rect x="{xs:.1f}" y="2" width="{xc - xs:.1f}" height="{H_svg - 4}" fill="#2f6bff" fill-opacity="0.07"/>')
        els.append(f'<line x1="{xs:.1f}" x2="{xs:.1f}" y1="2" y2="{H_svg - 2}" stroke="#18874a" stroke-width="1.5" stroke-dasharray="3,2"/>')
    xc = pad_x + cut_slot * bw
    els.append(f'<line x1="{xc:.1f}" x2="{xc:.1f}" y1="2" y2="{H_svg - 2}" stroke="#cf2d47" stroke-width="2"/>')
    els.append("</svg>")
    return "".join(els)


_waveform_overlap_svg = waveform_overlap_svg


def render(plan: dict, times: Optional[dict] = None, title: Optional[str] = None,
           sections: Optional[list] = None, flags: Optional[dict] = None,
           features: Optional[dict[str, TrackFeatures]] = None) -> str:
    """plan: Store.plan(...) output. times: {track_id: [downbeat seconds...]} for cue times.
    flags: {(a_id, b_id): [flag dicts]} from qa.flags_for, shown on the cards.
    features: optional {track_id: TrackFeatures} to draw stacked 3-band + vocal overlap strips."""
    tr = plan["tracks"]; N = len(tr)
    info = {t["pos"]: t["info"] for t in tr}
    rows = [info[t["pos"]]["out"] for t in tr if t["pos"] < N and info[t["pos"]].get("out")]
    TR = {t["pos"]: dict(t=info[t["pos"]].get("title", t["track_id"]), a=info[t["pos"]].get("artist", ""),
                         bpm=info[t["pos"]].get("bpm", 0), cam=info[t["pos"]].get("camelot") or "",
                         groove=info[t["pos"]].get("groove") or "", id=t["track_id"]) for t in tr}
    P = {t["pos"]: t for t in tr}
    times = times or {}
    flags = flags or {}
    features = features or {}
    sections = sections or auto_sections([TR[n]["bpm"] for n in range(1, N + 1)])
    cnt = Counter(r["technique"] for r in rows)

    def tm(n: int, bar: Optional[int]) -> str:
        ts = times.get(TR[n]["id"])
        if bar is None or not ts:
            return ""
        if bar > len(ts):
            return "end"
        s = ts[max(0, bar - 1)]
        return f"{int(s // 60)}:{s % 60:05.2f}"

    # BPM arc
    W, H, PL, PR, PT, PB = 960, 220, 44, 14, 16, 30
    bp = [TR[n]["bpm"] for n in TR]
    lo, hi = (min(bp) // 10) * 10 - 5, (max(bp) // 10 + 1) * 10 + 5
    X = lambda n: PL + (n - 1) * (W - PL - PR) / max(1, N - 1)
    Y = lambda b: PT + (hi - b) * (H - PT - PB) / max(1, hi - lo)
    svg = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="BPM across the set, with each transition marked by type">']
    for s0, s1, name, _ in sections:
        x0, x1 = X(s0) - 6, X(s1) + 6
        svg.append(f'<rect x="{x0:.1f}" y="{PT}" width="{x1 - x0:.1f}" height="{H - PT - PB}" class="band"/>')
        svg.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{H - 10}" class="ax mid">{e(name)}</text>')
    step = 20 if hi - lo > 60 else 10
    for b in range(int(lo // step * step + step), int(hi), step):
        svg.append(f'<line x1="{PL}" x2="{W - PR}" y1="{Y(b):.1f}" y2="{Y(b):.1f}" class="grid"/>'
                   f'<text x="{PL - 8}" y="{Y(b) + 4:.1f}" class="ax end">{b}</text>')
    svg.append('<polyline points="' + " ".join(f"{X(n):.1f},{Y(TR[n]['bpm']):.1f}" for n in range(1, N + 1)) + '" class="bpm"/>')
    for r in rows:
        n = r["a"]; fam = FAMCLS[TECHNIQUES[r["technique"]].family]
        cx = (X(n) + X(n + 1)) / 2; cy = (Y(TR[n]["bpm"]) + Y(TR[n + 1]["bpm"])) / 2
        svg.append(f'<a href="#t{n}"><circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" class="dot {fam}"><title>{n}. '
                   f'{e(TECHNIQUES[r["technique"]].name)}: {e(TR[n]["t"])} into {e(TR[n + 1]["t"])}</title></circle></a>')
    svg.append("</svg>")

    legend = [f'<button class="tech-card" type="button" data-filter="{k}" aria-pressed="false" id="f-{k}">'
              f'<span class="chip {FAMCLS[t.family]}">{e(t.name)}</span><span class="count">{cnt[k]}×</span>'
              f'<span class="how">{e(t.how)}</span></button>' for k, t in TECHNIQUES.items() if cnt[k]]

    def cue(lab: str, col: str, bar: int, t: str) -> str:
        where = "end of track" if t == "end" else f"bar {bar} <i>{e(t or '')}</i>"
        return f'<span class="cue c-{col}"><b>{e(lab)}</b> {where}</span>'

    cards = []
    for s0, s1, name, sub in sections:
        cards.append(f'<h3 class="sec"><span>{e(name)}</span><small>{e(sub)} · tracks {s0}-{s1}</small></h3>')
        for r in rows:
            n = r["a"]
            if not (s0 <= n <= s1):
                continue
            a, b = TR[n], TR[n + 1]; t = TECHNIQUES[r["technique"]]
            blend = r["family"] == "blend"
            arch_lbl = f" · {r['archetype'].replace('_', ' ')}" if r.get("archetype") else ""
            meta = (f"{r['overlap']}-bar blend" if blend else "cut") + f"{arch_lbl} · tempo gap {r['gap_pct']:g}%"
            if blend:
                out = [cue("OUT START", "r", r["out_start"], tm(n, r["out_start"])), cue("OUT DONE", "r", r["out_done"], tm(n, r["out_done"]))]
                ins = [cue("IN START", "g", r["b_in"], tm(n + 1, r["b_in"])), cue("IN DONE (DROP)", "g", r["b_land"], tm(n + 1, r["b_land"]))]
            else:
                out = [cue("OUT START", "r", r["out_start"], tm(n, r["out_start"])),
                       cue("OUT DONE: " + (t.out_word or "CUT"), "r", r["out_done"], tm(n, r["out_done"]))]
                if r.get("b_in") and r["b_in"] < r["b_land"]:
                    ins = [cue("IN START", "g", r["b_in"], tm(n + 1, r["b_in"])),
                           cue("DROP", "g", r["b_land"], tm(n + 1, r["b_land"]))]
                else:
                    ins = [cue("IN (DROP)", "g", r["b_land"], tm(n + 1, r["b_land"]))]
            fl = [f for f in (flags.get((a["id"], b["id"])) or []) if f.get("code") != "key_clash"]
            fl_html = ("<ul class=\"flags\">" + "".join(f"<li>{e(f['message'])}</li>" for f in fl) + "</ul>") if fl else ""
            pa, pb = P[n], P[n + 1]
            wf_svg = _waveform_overlap_svg(features.get(a["id"]), features.get(b["id"]), r)
            steps_list = deck_steps(r["technique"], r["family"], r.get("overlap") or 8, a["t"], b["t"],
                                    r["out_start"], r["out_done"], r.get("b_in") or r["b_land"], r["b_land"],
                                    a["bpm"], b["bpm"], has_safety_loop=(plan.get("profile") in ("festival_edm", "progressive_edm", "bass_edm")))
            steps_html = '<details class="steps-box"><summary>Deck steps (knob positions)</summary><ol>' + "".join(
                f"<li>{e(st)}</li>" for st in steps_list[:-1]
            ) + "</ol></details>"
            cards.append(f'''<article class="tx" id="t{n}" data-tech="{r['technique']}">
<div class="num">{n}<small>→{n + 1}</small></div>
<div class="body">
<div class="head"><span class="chip {FAMCLS[t.family]}">{e(t.name)}</span><span class="meta">{e(meta)}</span></div>
<div class="flow">
<div class="side"><div class="lbl">Out</div><div class="trk">{e(a['t'])} <span class="by">{e(a['a'])}</span></div><div class="spec">{a['bpm']:g} BPM · {e(a['cam'])} · <b>plays {_mmss(pa['play_sec'] or 0)}</b> (bars {pa['s']}-{pa['e']})</div><div class="cues">{''.join(out)}</div></div>
<div class="side"><div class="lbl">In</div><div class="trk">{e(b['t'])} <span class="by">{e(b['a'])}</span></div><div class="spec">{b['bpm']:g} BPM · {e(b['cam'])} · <b>plays {_mmss(pb['play_sec'] or 0)}</b> (bars {pb['s']}-{pb['e']})</div><div class="cues">{''.join(ins)}</div></div>
</div>
{wf_svg}
<p class="note">{e(r['note'])}</p>{fl_html}
{steps_html}
<p class="small">{e(r['tempo'])} <span class="key{' warn' if r['clash'] else ''}">Key: {e(r['key'])}</span></p>
<div class="rate" data-a="{e(a['id'])}" data-b="{e(b['id'])}"><button type="button" class="yes">Works</button><button type="button" class="no">Doesn't</button></div>
</div>
<label class="done" for="done-{n}"><input type="checkbox" id="done-{n}" data-n="{n}"> Practised</label>
</article>''')

    nb = sum(r["family"] == "blend" for r in rows)
    play = sorted(P[n]["play_sec"] or 0 for n in P)
    s = plan.get("summary") or {}
    brakes = ", ".join(f"#{r['a']}" for r in rows if r["technique"] == "brake") or "none"
    stops = ", ".join(f"#{r['a']}" for r in rows if r["technique"] == "stop") or "none"
    clashes = ", ".join(f"#{r['a']}" for r in rows if r["clash"] and r["family"] == "blend")
    rules = [
        ("Before you press Play", "Turn QUANTIZE ON (pad presses snap to the beat) and MASTER TEMPO ON (vocals stay in key when synced)."),
        ("4-Pad Layout & Safety Net", "Pad A (Green) = MIX IN · Pad B (Magenta) = DROP · Pad C (Red) = MIX OUT · Pad D (Orange) + ActiveLoop = 4-bar auto SAFETY LOOP."),
        ("Conservation of Tension", "Drop swaps ride A's riser straight into B's drop; Anthem entries let A finish its full drop before echoing into B's vocal breakdown."),
        ("Hook to hook", f"Every song gets real spotlight time before its mix-out: {_mmss(play[0])} to {_mmss(play[-1])} each (median {_mmss(play[len(play) // 2])})."),
        ("Save the big moments", f"Brakes: {brakes}. Dead stop: {stops}. Never the same transition technique twice in a row."),
        ("Key clashes stay short", (clashes + " blend across a key clash. Keep those to drums or filter.") if clashes else "No blend crosses a key clash."),
    ]
    name = title or plan.get("name") or f"Plan {plan.get('plan_id')}"
    stats = (f"<span><b>{N}</b>tracks</span><span><b>{min(bp):g}→{max(bp):g}</b>BPM</span>"
             f"<span><b>{nb}</b>blends</span><span><b>{len(rows) - nb}</b>cuts</span>"
             f"<span><b>~{_mmss(play[len(play) // 2])}</b>per track</span>"
             + (f"<span><b>~{round(s['minutes'])} min</b>set</span>" if s.get("minutes") else ""))
    key = re.sub(r"[^a-z0-9]+", "-", f"rbmcp-plan-{plan.get('plan_id', 0)}".lower())
    page = TEMPLATE.read_text(encoding="utf-8")
    rep = {"%%TITLE%%": e(name), "%%HEADLINE%%": f"{e(name)}: <em>every in and out</em>",
           "%%LEDE%%": e("Each card shows stacked 3-band waveforms (blue=bass, amber=mids, cyan=highs, pink=vocals), exact cue bars/times, and beginner knob-clock steps."),
           "%%STATS%%": stats, "%%SVG%%": "\n".join(svg), "%%LEGEND%%": "\n".join(legend), "%%CARDS%%": "\n".join(cards),
           "%%RULES%%": "\n".join(f"    <li><b>{e(a)}</b>{e(b)}</li>" for a, b in rules),
           "%%STORAGE_KEY%%": key, "%%PLAN_ID%%": str(int(plan.get("plan_id") or 0))}
    for k, v in rep.items():
        page = page.replace(k, v)
    return page
