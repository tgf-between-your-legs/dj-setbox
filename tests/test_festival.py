"""End-to-end festival fixtures. No rekordbox installation or external model required."""

import asyncio
import sqlite3
from collections import defaultdict

import pytest
import synth
from fastmcp import Client, FastMCP

from rekordbox_mcp import rbcore
from rekordbox_mcp.engine import audition, profiles, show, tools, windows
from rekordbox_mcp.engine.service import Engine
from rekordbox_mcp.engine.store import MIGRATIONS, Store

PROFILE = "kpop_festival"
DOUBLE = [
    ("Intro", 8, 0.1, 0.2, 0.2, 0),
    ("Verse 1", 12, 0.2, 0.5, 0.3, 0.8),
    ("Up", 8, 0.25, 0.8, 0.75, 0.6),
    ("Chorus", 16, 0.68, 0.72, 0.67, 0.9),
    ("Down", 8, 0.15, 0.3, 0.2, 0),
    ("Up", 8, 0.19, 0.6, 0.8, 0.8),
    ("Chorus", 16, 1, 0.98, 0.96, 0),
    ("Outro", 24, 0.3, 0.5, 0.4, 0),
]


class Library:
    def __init__(self, fs):
        self.fs = {f.id: f for f in fs}
        self.saved = defaultdict(list)
        self.serial = 0
        self.offline = False

    def reopen(self):
        assert not self.offline

    def content(self, tid):
        self.reopen()
        return self.fs[tid]

    def track_summary(self, f):
        return dict(
            id=f.id,
            title=f.title,
            artist=f.artist,
            bpm=f.bpm,
            genre="EDM" if f.id == "2" else "K-Pop",
            file="",
            comment="",
            camelot=f.camelot,
        )

    def playlist_tracks(self, pid):
        return [self.track_summary(f) for f in self.fs.values()]

    def analysis(self, f):
        return {"grid": {"_times": f.times, "_downbeats": f.db}}

    time_at_bar = staticmethod(rbcore.Library.time_at_bar)

    def cues(self, f, grid=None):
        return [
            dict(q, bar=rbcore.Library.bar_at(self.analysis(f)["grid"], q["position_sec"])) for q in self.saved[f.id]
        ]

    def write_cues(self, add, remove, label):
        created = []
        for tid, rows in self.saved.items():
            self.saved[tid] = [q for q in rows if q["cue_id"] not in remove]
        for q in add:
            self.serial += 1
            val = dict(q, cue_id=str(self.serial), type="memory", position="0", slot=None, created="now")
            self.saved[q["track_id"]].append(val)
            created.append(dict(val, position_ms=round(val["position_sec"] * 1000)))
        return dict(created=created, deleted=[dict(cue_id=x) for x in remove], backup="fake")


@pytest.fixture
def engine(store, monkeypatch):
    fs = [
        synth.make("1", 106, title="City Lights"),
        synth.make("2", 128, DOUBLE, seed=2, title="Lights Up"),
        synth.make("3", 150, synth.CLUB),
    ]
    lib = Library(fs)
    e = Engine(lib, store)
    e.features = lambda tid, refresh=False: lib.content(tid)
    monkeypatch.setattr("rekordbox_mcp.engine.features.load", lambda lib, store, tid: lib.content(tid))
    return e


def test_protected_drop_and_solo_build(engine):
    prof = profiles.load(PROFILE)
    f = engine.features("2")
    hits = windows.drops(f)
    assert hits[0]["bar"] == 61 and next(x for x in hits if x["bar"] == 45)["kind"] == "withdrawal"
    for plan in (engine.plan_set("p", profile=PROFILE), engine.optimize_set("p", profile=PROFILE, keep_order=True)):
        t = plan["tracks"][1]
        assert (t["s"], t["land"], t["e"], t["play_sec"]) == (29, 61, 77, 90)
        assert t["info"]["window"]["protected_end"] == 77
        assert plan["transitions"][0]["family"] == "cut"
        assert plan["transitions"][0]["b_in"] == 29
        assert "bar 29" in " ".join(engine.stage_audition(plan["plan_id"], [1])["deck_steps"][0]["steps"])
        assert engine.store.plan(plan["plan_id"])["tracks"][1]["info"]["window"]["recognition"] == 29
    bad = windows.rank(f, prof, dict(landing=61, exit=65))
    assert not bad["windows"] and bad["rejected"]
    with pytest.raises(ValueError, match="no protected play"):
        engine.plan_set("p", profile=PROFILE, pins={"windows": {"2": {"landing": 61, "exit": 65}}})


def test_beat_pickup_and_fine_offset_export(engine, tmp_path):
    spec = {"entry": 20.5, "landing": 29, "protected_end": 45, "exit": 53, "offsets": {"entry": -0.08}}
    p = engine.plan_set("p", profile=PROFILE, pins={"windows": {"2": spec}})
    pid = p["plan_id"]
    t = engine.store.plan(pid)["tracks"][1]
    assert t["s"] == 20.5
    q = next(q for q in engine.diff_plan(pid)["add"] if q["track_id"] == "2" and q["comment"].startswith("IN START"))
    assert q["beat"] == 3 and q["position_sec"] == pytest.approx(
        engine.features("2").time_at(20, 3) - 0.08, abs=0.00051
    )
    sheet = engine.render_run_sheet(pid, str(tmp_path / "sheet.html"))
    assert "bar 20.5" in (tmp_path / "sheet.html").read_text() and sheet["bytes"]
    assert engine.apply_plan(pid, False)["ok"]
    assert engine.diff_plan(pid)["add"] == []
    assert show.audit(engine, "p")["tracks"][1]["actual"]["entry"] == 20.5


def test_early_pad_preserved_and_overridable(engine):
    lib = engine.lib
    lib.saved["2"].append(
        dict(
            cue_id="pad",
            slot="A",
            type="hot",
            color="red",
            comment=None,
            created="now",
            position="0",
            position_sec=engine.features("2").time_at(2),
        )
    )
    settings = {"2": dict(use_pad="A", landing=29, exit=45)}
    p = engine.plan_set("p", profile=PROFILE, pins={"windows": settings})
    assert p["tracks"][1]["s"] == 2
    settings["2"].update(entry=21)
    p = engine.plan_set("p", profile=PROFILE, pins={"windows": settings})
    assert p["tracks"][1]["s"] == 21
    assert "check_pad" in p["tracks"][1]["info"]["window"]["flags"]
    assert engine.diff_plan(p["plan_id"])["foreign"][0]["cue_id"] == "pad"


def test_shared_and_edited_cues_survive(engine):
    a, b = [engine.plan_set(x, profile=PROFILE)["plan_id"] for x in ["a", "b"]]
    assert engine.apply_plan(a, False)["ok"]
    assert engine.apply_plan(b, False)["added"] == 0
    key = engine.lib.saved["2"][0]["cue_id"]
    assert engine.store.owners(["2"])[key] == {"playlist:a": a, "playlist:b": b}
    pins = {"windows": {"2": {"entry": 21, "landing": 29, "exit": 53}}}
    a2 = engine.plan_set("a", profile=PROFILE, pins=pins)["plan_id"]
    diff = engine.diff_plan(a2)
    assert not diff["delete"] and diff["protected"]
    assert engine.apply_plan(a2, False)["ok"]
    assert engine.store.owners(["2"])[key] == {"playlist:b": b}
    assert not engine.diff_plan(b)["add"]
    engine.lib.saved["2"][0]["comment"] = "This is my pad now"
    b2 = engine.plan_set("b", profile=PROFILE, pins=pins)["plan_id"]
    diff = engine.diff_plan(b2)
    assert any(r["cue_id"] == key and r["reason"] == "edited" for r in diff["protected"])
    assert diff["delete"] and all(r["cue_id"] != key for r in diff["delete"])


def test_ratings_require_explicit_intent_and_expire(engine):
    pid = engine.plan_set("p", profile=PROFILE)["plan_id"]
    row = next(q for q in engine.audition_queue(pid)["queue"] if q["pos"] == 1)
    pad = dict(
        type="hot",
        color="green",
        comment="works",
        cue_id="abc",
        slot="A",
        position_sec=engine.features("1").time_at(engine.store.plan(pid)["tracks"][0]["e"]),
    )
    engine.lib.saved["1"].append(pad)
    assert not engine.collect_ratings(pid)["rated"]
    pad["comment"] = f"RBMCP {row['transition_key']} NO"
    assert engine.collect_ratings(pid)["rated"][0]["works"] is False
    assert engine.audition_queue(pid)["already_rated"] == 1
    new = engine.plan_set("p", profile=PROFILE, pins={"windows": {"2": {"entry": 53, "landing": 61}}})["plan_id"]
    assert engine.audition_queue(new)["already_rated"] == 0
    assert not engine.collect_ratings(new)["rated"]
    with pytest.raises(ValueError):
        audition.rate(engine, new, 1, True, row["transition_key"])
    with pytest.raises(ValueError):
        engine.import_ratings({"plan_id": pid, "ratings": [dict(a="1", b="2", works="false")]})
    engine.features("2").beat[0, 0] += 0.1
    assert engine.audition_queue(pid)["already_rated"] == 0


def test_mcp_roundtrip_and_offline(engine, monkeypatch):
    monkeypatch.setattr(tools, "_engine", engine)
    app = FastMCP("festival-test")
    tools.register(app, engine.lib)

    async def run():
        async with Client(app) as c:

            async def call(name, **kw):
                return (await c.call_tool(name, kw)).data

            assert (await call("rank_all_drops", track_id="2"))[0]["bar"] == 61
            assert await call("find_signature_moments", track_id="2")
            assert (await call("rank_play_windows", track_id="2"))["windows"]
            choices = await call("suggest_creative_transitions", a_id="1", b_id="2", callback="opener")
            assert {"wordplay", "callback"} <= {r["idea"] for r in choices}
            result = await call(
                "validate_transition", a_id="2", b_id="3", a_entry=29, a_land=29, a_exit=61, b_entry=21, b_land=29
            )
            assert result["a_exit"] == 61 and any(f["code"] == "exit_on_peak" for f in result["flags"])
            first = await call("plan_set", playlist_id="p", profile=PROFILE)
            pid = first["plan_id"]
            alt = await call(
                "optimize_set",
                playlist_id="p",
                profile=PROFILE,
                keep_order=True,
                constraints={"locked_sequences": [["1", "2"]], "windows": {"2": {"entry": 53}}},
            )
            assert (await call("get_plan", plan_id=pid))["tracks"][1]["e"] == 77
            queue = await call("audition_queue", plan_id=pid)
            q = queue["queue"][0]
            assert (
                await call(
                    "rate_transition", plan_id=pid, pos=q["pos"], transition_key=q["transition_key"], works=True
                )
            )["works"]
            before = await call("audit_set", playlist_id="p", plan_id=pid)
            assert before["issues"]["incomplete_cues"] == 3 and before["proposed"]["changes"]
            engine.lib.offline = True
            assert await call("list_plans")
            assert (await call("audit_set", snapshot_id=before["snapshot_id"]))["tracks"] == before["tracks"]
            comp = await call("compare_sets", before_id=pid, after_id=alt["plan_id"])
            assert comp["ab_queue"]
            blocks = await call(
                "build_show_blocks",
                plan_id=alt["plan_id"],
                budgets=[{"name": "A", "minutes": 1}, {"name": "B", "minutes": 2}],
            )
            assert blocks["blocks"][0]["end"] == 2
            assert blocks["duration_sec"] == alt["summary"]["duration_sec"]

    asyncio.run(run())


def test_migrate_existing_ledger(tmp_path):
    path = tmp_path / "existing.db"
    with sqlite3.connect(path) as c:
        for sql in MIGRATIONS[:4]:
            c.executescript(sql)
        c.execute("PRAGMA user_version=4")
        c.execute("INSERT INTO plan(plan_id,playlist_id,profile,params,created_at) VALUES(1,'A','kpop','{}','now')")
        c.execute("INSERT INTO cue_ledger(cue_id,track_id,plan_id,created_at) VALUES('cue','1',1,'now')")
    store = Store(path)
    assert store.owners(["1"]) == {"cue": {"playlist:A": 1}}
    store.close()


def test_dynamic_grid_and_runtime(engine):
    f = engine.features("2")
    f.times[120:] += 2.0
    plan = engine.optimize_set(
        "p",
        profile=PROFILE,
        keep_order=True,
        constraints={"minutes": 5, "windows": {"2": {"entry": 21, "landing": 29, "exit": 45}}},
    )
    assert plan["tracks"][1]["play_sec"] == 47
    assert plan["summary"]["runtime_error_sec"] == pytest.approx(plan["summary"]["duration_sec"] - 300)
    assert "short_play" in plan["tracks"][1]["info"]["window"]["flags"]


def test_feature_change_blocks_apply(engine):
    pid = engine.plan_set("p", profile=PROFILE)["plan_id"]
    engine.features("2").times[8] += 0.05
    with pytest.raises(ValueError, match="changed"):
        engine.apply_plan(pid, False)
    assert engine.lib.serial == 0


def test_preferences_are_show_scoped(engine):
    engine.store.set_preference("p", "2", dict(entry=21, landing=29, exit=53, role="wildcard"))
    plan = engine.plan_set("p", profile=PROFILE)
    assert plan["tracks"][1]["info"]["window"]["role"] == "wildcard"
    assert engine.plan_set("other", profile=PROFILE)["tracks"][1]["s"] == 29
    assert (
        engine.optimize_set("p", profile=PROFILE, keep_order=True, constraints={"windows": {"2": {"entry": 18}}})[
            "tracks"
        ][1]["s"]
        == 18
    )
    engine.store.set_preference("p", "2", None)
    assert engine.store.preferences("p") == {}


def test_order_spacing_cooldown_and_locked_run():
    from rekordbox_mcp.engine import optimizer

    fs = [synth.make(str(i), 128, artist=str(i % 6)) for i in range(12)]
    kinds = {f.id: "edm" if i < 4 else "kpop" for i, f in enumerate(fs)}
    c = optimizer.OrderConstraints(kinds=kinds, artist_cooldown=2, edm_spacing=[2, 3])
    p = optimizer.optimize_order(fs, profiles.load(PROFILE), c, iters=6000)
    order = p["order"]
    edm = [i for i, x in enumerate(order) if kinds[x] == "edm"]
    assert all(3 <= j - i <= 4 for i, j in zip(edm, edm[1:]))
    assert all(abs(order.index(str(i)) - order.index(str(i + 6))) > 2 for i in range(6))
    c.adjacent = [("8", "3"), ("3", "9"), ("9", "0")]
    p = optimizer.optimize_order(fs, profiles.load(PROFILE), c, iters=0)
    assert not p["violations"]


def test_blends_subtract_incoming_preroll_once(engine):
    engine.lib.fs["1"] = synth.make("1", 128, synth.CLUB)
    p = engine.plan_set(
        "p",
        profile=PROFILE,
        pins={
            "windows": {"2": {"entry": 53, "landing": 61, "exit": 77}},
            "pairs": [{"a": "1", "b": "2", "family": "blend"}],
        },
    )
    assert p["tracks"][0]["overlap"] == 8
    assert p["summary"]["duration_sec"] == pytest.approx(sum(t["play_sec"] for t in p["tracks"]) - 15, abs=0.01)
    engine.apply_plan(p["plan_id"], False)
    assert show.audit(engine, "p")["duration_sec"] == pytest.approx(p["summary"]["duration_sec"], abs=0.03)
