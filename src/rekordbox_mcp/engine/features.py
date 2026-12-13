"""Per-beat, 150-fps micro-rhythm, structural, and emotional track features from rekordbox ANLZ.

Inputs come from the track's ANLZ files: the beat grid (PQTZ), the 3-band detail waveform
(PWV7, 150 frames/s of (low, mid, high)), rekordbox's vocal detection (PVDI) and phrases
(PSSI, including mood, bank, Up/Down variants, and fill beats). `compute()` is pure numpy so it
can be tested on synthetic tracks; `load()` reads a real track through rbcore and caches the
result in the engine store.

Tier-1 EDM intelligence encoded here:
* 150 fps band-specific onset envelopes separate percussive kick punch & snare rolls from
  sustained 808 sub-pads and synth chords.
* Groove classifier distinguishes 4-on-the-floor (house / big room), half-time (trap / dubstep /
  melodic bass), and breakbeat / DnB feels.
* Directional tension / arousal / valence curves and an EDM section state machine identify
  cold vocal pickups, emotional breakdowns, rising builds, pre-drop vocal/silence fakeouts,
  drop subtypes (bigroom / euphoric / heavy / vocal), and clean post-drop outros.
* Self-similarity & energy step-down closure scoring prevents slicing choruses in half.
* Millisecond grid-lag, piecewise beat-phase (mid-song beat-3 flips), and sub-beat vocal pickup
  (anacrusis) guards ensure cues never clip the first word of a hook.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

ANALYSIS_VERSION = 3
WAVE_FPS = 150
BASS_ON = 45        # bar-map low level (0-100) that counts as "bass playing"
VOCAL_ON = 40       # % of a bar rekordbox marks as voice (level >= 2)
W = np.array([1.0, 0.7, 0.5, 0.8])   # novelty weights: low, mid, high, vocal

# columns of TrackFeatures.rows (kept strictly at 9 columns for backwards compatibility)
ROW_BAR, ROW_SEC, ROW_PHRASE, ROW_LOW, ROW_MID, ROW_HIGH, ROW_VOCAL, ROW_BASS, ROW_VOC = range(9)

# columns of TrackFeatures.micro (per-beat 150 fps transient descriptors)
MIC_KICK, MIC_SUB, MIC_SNARE, MIC_FLUX = range(4)

# columns of TrackFeatures.emotion (per-bar perceptual descriptors, 0..1)
EMO_AROUSAL, EMO_VALENCE, EMO_TENSION = range(3)

DROP_ROLES = {"drop_bigroom", "drop_euphoric", "drop_heavy", "drop_vocal"}


@dataclass
class TrackFeatures:
    id: str
    bpm: float
    times: np.ndarray            # beat times (s)
    beats: np.ndarray            # beat number in bar (1-4) per beat
    beat: np.ndarray             # (n_beats, 4): low, mid, high (0-1, vs 95th pct), vocal fraction
    db: np.ndarray               # beat index of each downbeat
    rows: list[list]             # per bar: bar, sec, phrase, low, mid, high, vocal (0-100), bass flag, vocal flag
    phrases: list[dict]          # {name, start (fractional bar), bars, kind?, fill_at_beat?}
    title: str = ""
    artist: str = ""
    key: Optional[str] = None
    camelot: Optional[str] = None
    length: float = 0.0
    mood: Optional[str] = None
    bank: Optional[str] = None
    folder_path: Optional[str] = None
    warnings: list[str] = field(default_factory=list)
    # Tier-1 high-resolution & emotional descriptors
    micro: Optional[np.ndarray] = None           # (n_beats, 4): kick_punch, sub_sustain, snare_hat, onset_flux
    raw_p95: list[float] = field(default_factory=lambda: [180.0, 180.0, 180.0])
    raw_rms: Optional[np.ndarray] = None         # (n_bars,) 0..1 un-normalised cross-track loudness
    vocal_sustained: Optional[np.ndarray] = None # (n_bars,) 0..1 continuous lead singing (vs short chops)
    pickup_ms: Optional[np.ndarray] = None       # (n_bars,) negative ms offset if vocal/stab pickup precedes bar
    emotion: Optional[np.ndarray] = None         # (n_bars, 3): arousal, valence, tension (0..1)
    bar_roles: list[str] = field(default_factory=list)
    edm_sections: list[dict] = field(default_factory=list)
    groove_type: str = "four_on_floor"           # four_on_floor | half_time | breakbeat | pop_groove
    beat_profile: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])
    grid_lag_ms: float = 0.0
    grid_iqr_ms: float = 0.0
    grid_drift_ms: float = 0.0
    piecewise_phase: list[dict] = field(default_factory=list)
    deep: Optional[dict] = None                  # populated optionally by Tier-2 local audio + lyric analyzer
    _bars: Optional[np.ndarray] = None
    _micro_bars: Optional[np.ndarray] = None
    _strength: Optional[np.ndarray] = None
    _closure: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        nb = len(self.db)
        nbt = len(self.times)
        if self.micro is None or len(self.micro) != nbt:
            # Synthesise sensible defaults when loaded from older v2 JSON
            lo = self.beat[:, 0] if len(self.beat) == nbt else np.zeros(nbt)
            hi = self.beat[:, 2] if len(self.beat) == nbt else np.zeros(nbt)
            self.micro = np.column_stack([np.clip(lo, 0, 1), np.clip(lo * 0.7, 0, 1),
                                          np.clip(hi * 0.7, 0, 1), np.clip((lo + hi) * 0.4, 0, 1)])
        if self.raw_rms is None or len(self.raw_rms) != nb:
            B = self.bars
            scale = float(np.mean(self.raw_p95)) / 255.0 if self.raw_p95 else 0.7
            self.raw_rms = np.clip(B[:, :3].mean(1) * scale, 0.0, 1.0) if len(B) else np.zeros(nb)
        if self.vocal_sustained is None or len(self.vocal_sustained) != nb:
            self.vocal_sustained = np.array([(r[ROW_VOCAL] or 0) / 100.0 for r in self.rows], float) if self.rows else np.zeros(nb)
        if self.pickup_ms is None or len(self.pickup_ms) != nb:
            self.pickup_ms = np.zeros(nb, float)
        if self.emotion is None or len(self.emotion) != nb or not self.bar_roles:
            emo, roles, secs = _derive_edm_anatomy(self)
            if self.emotion is None or len(self.emotion) != nb:
                self.emotion = emo
            if not self.bar_roles:
                self.bar_roles = roles
            if not self.edm_sections:
                self.edm_sections = secs

    # -- derived -----------------------------------------------------------------
    @property
    def n_bars(self) -> int:
        return len(self.db)

    @property
    def bar_sec(self) -> float:
        return 240.0 / self.bpm if self.bpm else 2.0

    @property
    def beat_sec(self) -> float:
        return 60.0 / self.bpm if self.bpm else 0.5

    @property
    def bars(self) -> np.ndarray:
        """(n_bars, 4) mean of the beat features over each bar's 4 beats."""
        if self._bars is None:
            self._bars = np.array([self.beat[i:i + 4].mean(0) for i in self.db]) if len(self.db) else np.zeros((0, 4))
        return self._bars

    @property
    def micro_bars(self) -> np.ndarray:
        """(n_bars, 4) mean of per-beat 150 fps micro-rhythm features per bar."""
        if self._micro_bars is None:
            self._micro_bars = np.array([self.micro[i:i + 4].mean(0) for i in self.db]) if len(self.db) else np.zeros((0, 4))
        return self._micro_bars

    @property
    def strength(self) -> np.ndarray:
        """strength[b] for 1-based bar b: how hard the sound changes going into bar b."""
        if self._strength is None:
            self._strength = strength(self.bars)
        return self._strength

    @property
    def closure(self) -> np.ndarray:
        """closure[b] for 1-based bar b: how cleanly a musical phrase/hook finishes entering bar b."""
        if self._closure is None:
            self._closure = _compute_closure(self)
        return self._closure

    def row(self, bar: int) -> list:
        return self.rows[bar - 1]

    def role(self, bar: int) -> str:
        if 1 <= bar <= len(self.bar_roles):
            return self.bar_roles[bar - 1]
        return "verse"

    def section_at(self, bar: int) -> Optional[dict]:
        for s in self.edm_sections:
            if s["from_bar"] <= bar <= s["to_bar"]:
                return s
        return None

    def win(self, a: int, b: int, col: int) -> float:
        """Mean of a bar-map column over bars [a, b)."""
        rs = [self.rows[x - 1] for x in range(max(1, a), min(b, self.n_bars + 1))]
        return sum(r[col] for r in rs) / len(rs) if rs else 0.0

    def energy(self, a: int, b: int) -> float:
        """Mean low+mid over bars [a, b)."""
        B = self.bars[max(0, a - 1):max(a, b - 1)]
        return float((B[:, 0] + B[:, 1]).mean()) if len(B) else 0.0

    def raw_energy(self, a: int, b: int) -> float:
        """Cross-track un-normalised energy (0..1) over bars [a, b)."""
        if self.raw_rms is None or not len(self.raw_rms):
            return self.energy(a, b) * 0.5
        seg = self.raw_rms[max(0, a - 1):max(a, b - 1)]
        return float(seg.mean()) if len(seg) else 0.0

    def kick_win(self, a: int, b: int) -> float:
        """Mean percussive kick punch (0..1) over bars [a, b)."""
        M = self.micro_bars[max(0, a - 1):max(a, b - 1)]
        return float(M[:, MIC_KICK].mean()) if len(M) else 0.0

    def sub_win(self, a: int, b: int) -> float:
        """Mean sustained sub-bass floor (0..1) over bars [a, b)."""
        M = self.micro_bars[max(0, a - 1):max(a, b - 1)]
        return float(M[:, MIC_SUB].mean()) if len(M) else 0.0

    def flux_win(self, a: int, b: int) -> float:
        """Mean 150 fps onset flux / busyness (0..1) over bars [a, b)."""
        M = self.micro_bars[max(0, a - 1):max(a, b - 1)]
        return float(M[:, MIC_FLUX].mean()) if len(M) else 0.0

    def sustained_vocal_win(self, a: int, b: int) -> float:
        """Mean continuous lead vocal fraction (0..100) over bars [a, b)."""
        if self.vocal_sustained is None or not len(self.vocal_sustained):
            return self.win(a, b, ROW_VOCAL)
        seg = self.vocal_sustained[max(0, a - 1):max(a, b - 1)]
        return float(seg.mean() * 100.0) if len(seg) else 0.0

    def emotion_win(self, a: int, b: int) -> tuple[float, float, float]:
        """Mean (arousal, valence, tension) over bars [a, b)."""
        if self.emotion is None or not len(self.emotion):
            return 0.5, 0.5, 0.0
        seg = self.emotion[max(0, a - 1):max(a, b - 1)]
        if not len(seg):
            return 0.5, 0.5, 0.0
        m = seg.mean(0)
        return float(m[0]), float(m[1]), float(m[2])

    def riser_score(self, end_bar: int, span: int = 8) -> float:
        """How strongly bars [end_bar - span, end_bar) act as an EDM tension riser / build (0..1.5)."""
        a = max(1, end_bar - span)
        b = min(self.n_bars, end_bar)
        if b - a < 3:
            return 0.0
        B = self.bars[a - 1:b - 1]
        M = self.micro_bars[a - 1:b - 1]
        if len(B) < 3:
            return 0.0
        x = np.linspace(-1.0, 1.0, len(B))
        mh = 0.5 * B[:, 1] + 0.5 * B[:, 2]
        slope_mh = float(np.dot(x, mh - mh.mean()) / max(1e-6, np.dot(x, x)))
        flux = M[:, MIC_FLUX]
        slope_flux = float(np.dot(x, flux - flux.mean()) / max(1e-6, np.dot(x, x)))
        bass_withheld = float(1.0 - np.clip(B[:, 0].mean(), 0.0, 1.0))
        ph_bonus = 0.25 if any((self.rows[k][ROW_PHRASE] or "").startswith("Up") for k in range(a - 1, b - 1)) else 0.0
        fill_bonus = 0.15 if any(p.get("fill_at_beat") and a <= p["start"] + p["bars"] <= end_bar + 1 for p in self.phrases) else 0.0
        pre_break = 0.25 if self.is_break(end_bar - 1) or (end_bar >= 3 and B[-1, 0] < 0.2) else 0.0
        raw = max(0.0, slope_mh * 1.4) + max(0.0, slope_flux * 1.2) + 0.35 * bass_withheld + ph_bonus + fill_bonus + pre_break
        return float(np.clip(raw, 0.0, 1.5))

    def is_dead_air(self, a: int, b: int) -> bool:
        """True if >35% of bars in [a, b) are near-silent with no beat and no vocal (dead run-up)."""
        a = max(1, a); b = min(self.n_bars + 1, b)
        if b <= a:
            return False
        B = self.bars[a - 1:b - 1]
        M = self.micro_bars[a - 1:b - 1]
        tot = B[:, 0] + B[:, 1] + B[:, 2]
        quiet = (tot < 0.22) & (B[:, 3] < 0.15) & (M[:, MIC_KICK] < 0.12)
        # More than 2 consecutive quiet bars or >40% of the window is dead air
        if quiet.mean() >= 0.45 and (b - a) >= 4:
            return True
        run = 0
        for q in quiet:
            run = run + 1 if q else 0
            if run >= 3:
                return True
        return False

    def is_mid_chorus(self, bar: int) -> bool:
        """True if `bar` slices through the middle of an active vocal chorus or sustained drop."""
        if bar <= 2 or bar >= self.n_bars:
            return False
        # Check Tier-2 synced lyrics and Tier-3 neural vocal-hook closure first when available
        if self.deep:
            if self.deep.get("lyrics_mid_sentence") and bar in set(self.deep["lyrics_mid_sentence"]):
                return True
            ml_st = self.deep.get("ml_struct") or {}
            vhc = ml_st.get("vocal_hook_closure") or []
            if 0 <= bar < len(vhc) and float(vhc[bar]) <= -0.50:
                return True
        r_prev = self.role(bar - 1)
        r_cur = self.role(bar)
        if r_prev in DROP_ROLES and r_cur == r_prev:
            sec = self.section_at(bar)
            if sec and sec["from_bar"] < bar <= sec["to_bar"]:
                into = bar - sec["from_bar"]
                rem = sec["to_bar"] - bar + 1
                # Cutting 2-6 bars into an 8/16-bar chorus or with <4 bars left chops the hook
                if into % 8 != 0 or (into < 8 and sec["bars"] >= 8 and self.strength[bar] < 0.45):
                    return True
                if 1 <= rem <= 3 and self.sustained_vocal_win(bar - 2, bar + 2) >= 45:
                    return True
        return False

    def pickup_offset_ms(self, bar: int) -> int:
        """Negative millisecond pre-roll (e.g. -180 ms) if a vocal/hook pickup starts right before `bar`,
        combined with subtle grid-lag alignment so transients/words are never clipped."""
        if bar < 1 or bar > self.n_bars:
            return 0
        p = int(round(float(self.pickup_ms[bar - 1]))) if self.pickup_ms is not None else 0
        # Also consult Tier-2 synced lyric pickup if present
        if self.deep and isinstance(self.deep.get("lyric_pickups_ms"), dict):
            lp = self.deep["lyric_pickups_ms"].get(str(bar))
            if lp is not None:
                p = min(p, int(lp))
        lag = int(round(self.grid_lag_ms)) if abs(self.grid_lag_ms) <= 120 and self.grid_iqr_ms <= 35 else 0
        if p < -25:
            return max(-1200, p)
        return lag if abs(lag) >= 25 else 0

    def local_beat_offset(self, bar: int, global_fix: int = 0) -> int:
        """Beat offset at `bar`: honours explicit `global_fix` if non-zero, else neural `Beat This!` or ANLZ piecewise phase."""
        if global_fix != 0:
            return global_fix
        if self.deep and isinstance(self.deep.get("ml_beats"), dict):
            mb = self.deep["ml_beats"]
            for seg in mb.get("piecewise_phase") or []:
                if seg.get("from_bar", 1) <= bar and float(seg.get("confidence", 0)) >= 0.75:
                    return int(seg["beat_offset"])
            if float(mb.get("phase_confidence") or 0.0) >= 0.72 and int(mb.get("suggested_grid_fix") or 0) != 0:
                return int(mb["suggested_grid_fix"])
        for seg in self.piecewise_phase:
            if seg["from_bar"] <= bar <= seg["to_bar"] and seg.get("confidence") == "high":
                return int(seg["beat_offset"])
        return 0

    def bass_up(self, b: int) -> float:
        B = self.bars; k = b - 1
        if k < 1 or k + 2 > len(B):
            return 0.0
        return float(B[k:k + 2, 0].mean() - B[max(0, k - 2):k, 0].mean())

    def is_break(self, x: int) -> bool:
        """Bar x is a short break: its bass is well below the bars either side."""
        B = self.bars
        if x < 2 or x + 1 > len(B):
            return False
        lo = B[x - 1, 0]
        return bool(lo < 0.6 * B[x - 2, 0] and lo < 0.6 * B[x, 0] and B[x, 0] > 0.4)

    def is_pre_drop_callout(self, drop_bar: int) -> tuple[bool, int]:
        """(True, callout_bars) if 1-2 bars right before `drop_bar` are a dramatic silent/vocal pre-drop hook."""
        if drop_bar < 3 or drop_bar > self.n_bars:
            return False, 0
        for span in (1, 2):
            a = drop_bar - span
            if a < 2:
                continue
            lo = self.energy(a, drop_bar)
            lo_after = self.energy(drop_bar, min(self.n_bars + 1, drop_bar + 4))
            lo_before = self.energy(max(1, a - 4), a)
            voc = self.win(a, drop_bar, ROW_VOCAL)
            if lo_after > 0.65 and self.bars[a - 1:drop_bar - 1, 0].mean() < 0.22 and (lo_before > 0.35 or voc >= 35):
                return True, span
        return False, 0

    def change_beat(self, bar: int) -> int:
        """Beat offset (-3..3) from the bar's downbeat where the biggest single change happens."""
        k0 = self.db[bar - 1]; e = self.beat; best = None
        for off in range(-3, 4):
            k = k0 + off
            if k < 2 or k + 2 >= len(e):
                continue
            v = float((np.abs(e[k:k + 2].mean(0) - e[k - 2:k].mean(0)) * W).sum())
            if best is None or v > best[0]:
                best = (v, off)
        return best[1] if best else 0

    def chorus_starts(self) -> list[int]:
        out = []
        for p in self.phrases:
            s = int(round(p["start"]))
            if p["name"].startswith("Chorus") and s >= 5 and self.win(s, s + 4, ROW_BASS) >= .75:
                out.append(s)
        return out

    def entry_points_for(self, land_bar: int, max_runup_bars: int = 32) -> list[dict]:
        """Musical entry candidates `(s, archetype)` leading into `land_bar` (for cuts, washes, or blends)."""
        cands: list[dict] = [{"s": land_bar, "archetype": "drop_swap", "runup_bars": 0,
                              "note": "direct drop entry"}]
        callout, c_bars = self.is_pre_drop_callout(land_bar)
        if callout and land_bar - c_bars >= 1:
            cands.append({"s": land_bar - c_bars, "archetype": "pre_drop_vocal", "runup_bars": c_bars,
                          "note": f"{c_bars}-bar pre-drop callout into drop"})
        # Riser / build entries (4, 8, 16 bars before land_bar)
        for span in (4, 8, 16):
            s = land_bar - span
            if s < 1 or span > max_runup_bars:
                continue
            if self.is_dead_air(s, land_bar):
                continue
            rs = self.riser_score(land_bar, span)
            role_s = self.role(s)
            on_sec = any(abs(sec["from_bar"] - s) <= 1 for sec in self.edm_sections)
            if rs >= 0.35 or role_s in ("riser_build", "breakdown_emotion", "cold_vocal_pickup") or on_sec:
                arch = "riser_build" if rs >= 0.45 or role_s == "riser_build" else "breakdown_anthem"
                cands.append({"s": s, "archetype": arch, "runup_bars": span,
                              "riser_score": round(rs, 2), "note": f"{span}-bar {arch.replace('_', ' ')} into drop"})
        # Longer anthem breakdown entry (24 or 32 bars) if clear melodic/vocal breakdown starts there
        for span in (24, 32):
            s = land_bar - span
            if s < 1 or span > max_runup_bars or self.is_dead_air(s, land_bar):
                continue
            sec = self.section_at(s)
            if sec and abs(sec["from_bar"] - s) <= 1 and sec["role"] in ("breakdown_emotion", "verse", "riser_build"):
                if self.strength[s] >= 0.35:
                    cands.append({"s": sec["from_bar"], "archetype": "breakdown_anthem",
                                  "runup_bars": land_bar - sec["from_bar"],
                                  "note": f"{land_bar - sec['from_bar']}-bar emotional breakdown into drop"})
        # Cold vocal / motif intro at top of track (bars 1..5) if land_bar is early (<= 29) and no dead air
        if land_bar <= min(29, max_runup_bars + 5):
            first_active = next((b for b in range(1, min(6, land_bar))
                                 if (self.bars[b - 1, :3].sum() >= 0.25 or self.bars[b - 1, 3] >= 0.25)), None)
            if first_active and not self.is_dead_air(first_active, land_bar):
                if all(c["s"] != first_active for c in cands):
                    voc0 = self.win(first_active, min(land_bar, first_active + 4), ROW_VOCAL)
                    arch = "cold_vocal_pickup" if voc0 >= 30 and self.kick_win(first_active, first_active + 2) < 0.3 else "intro_groove"
                    cands.append({"s": first_active, "archetype": arch, "runup_bars": land_bar - first_active,
                                  "note": f"track intro ({arch.replace('_', ' ')}) into drop"})
        # Deduplicate preserving order
        seen: set[int] = set()
        out = []
        for c in cands:
            if 1 <= c["s"] <= land_bar and c["s"] not in seen:
                seen.add(c["s"])
                out.append(c)
        return out

    def time_at(self, bar: int, beat: int = 1, offset_ms: int = 0) -> Optional[float]:
        if bar < 1 or bar > self.n_bars:
            return None
        i = int(self.db[bar - 1]) + beat - 1
        base = float(self.times[min(max(0, i), len(self.times) - 1)])
        return max(0.0, base + offset_ms / 1000.0)

    def key_at_bar(self, bar: int) -> tuple[Optional[str], Optional[str]]:
        """(key_name, camelot) at `bar`, using Tier-2 sectional audio chroma when available, else track key."""
        if self.deep and self.deep.get("section_keys"):
            for sk in self.deep["section_keys"]:
                if sk["from_bar"] <= bar <= sk["to_bar"] and sk.get("camelot"):
                    return sk.get("key"), sk.get("camelot")
        return self.key, self.camelot

    # -- serialisation -------------------------------------------------------------
    def to_json(self) -> dict:
        return dict(
            id=self.id, bpm=self.bpm, times=self.times.tolist(), beats=self.beats.tolist(),
            beat=self.beat.tolist(), db=self.db.tolist(), rows=self.rows, phrases=self.phrases,
            title=self.title, artist=self.artist, key=self.key, camelot=self.camelot,
            length=self.length, mood=self.mood, bank=self.bank, folder_path=self.folder_path,
            warnings=self.warnings,
            micro=self.micro.tolist() if self.micro is not None else None,
            raw_p95=[float(x) for x in self.raw_p95],
            raw_rms=self.raw_rms.tolist() if self.raw_rms is not None else None,
            vocal_sustained=self.vocal_sustained.tolist() if self.vocal_sustained is not None else None,
            pickup_ms=self.pickup_ms.tolist() if self.pickup_ms is not None else None,
            emotion=self.emotion.tolist() if self.emotion is not None else None,
            bar_roles=self.bar_roles, edm_sections=self.edm_sections,
            groove_type=self.groove_type, beat_profile=self.beat_profile,
            grid_lag_ms=self.grid_lag_ms, grid_iqr_ms=self.grid_iqr_ms, grid_drift_ms=self.grid_drift_ms,
            piecewise_phase=self.piecewise_phase,
        )

    @classmethod
    def from_json(cls, d: dict) -> "TrackFeatures":
        return cls(
            id=d["id"], bpm=d["bpm"], times=np.array(d["times"], float), beats=np.array(d["beats"], int),
            beat=np.array(d["beat"], float).reshape(-1, 4), db=np.array(d["db"], int), rows=d["rows"],
            phrases=d["phrases"], title=d.get("title", ""), artist=d.get("artist", ""), key=d.get("key"),
            camelot=d.get("camelot"), length=d.get("length", 0.0), mood=d.get("mood"),
            bank=d.get("bank"), folder_path=d.get("folder_path"), warnings=d.get("warnings", []),
            micro=np.array(d["micro"], float).reshape(-1, 4) if d.get("micro") is not None else None,
            raw_p95=d.get("raw_p95") or [180.0, 180.0, 180.0],
            raw_rms=np.array(d["raw_rms"], float) if d.get("raw_rms") is not None else None,
            vocal_sustained=np.array(d["vocal_sustained"], float) if d.get("vocal_sustained") is not None else None,
            pickup_ms=np.array(d["pickup_ms"], float) if d.get("pickup_ms") is not None else None,
            emotion=np.array(d["emotion"], float).reshape(-1, 3) if d.get("emotion") is not None else None,
            bar_roles=d.get("bar_roles") or [], edm_sections=d.get("edm_sections") or [],
            groove_type=d.get("groove_type", "four_on_floor"),
            beat_profile=d.get("beat_profile") or [1.0, 1.0, 1.0, 1.0],
            grid_lag_ms=float(d.get("grid_lag_ms", 0.0)),
            grid_iqr_ms=float(d.get("grid_iqr_ms", 0.0)),
            grid_drift_ms=float(d.get("grid_drift_ms", 0.0)),
            piecewise_phase=d.get("piecewise_phase") or [],
        )


# ----------------------------------------------------------------------------- pure maths
def strength(B: np.ndarray) -> np.ndarray:
    n = len(B); s = np.zeros(n + 2)
    for k in range(1, n):
        n1 = float((np.abs(B[k] - B[k - 1]) * W).sum())
        n2 = float((np.abs(B[k:k + 2].mean(0) - B[max(0, k - 2):k].mean(0)) * W).sum())
        s[k + 1] = 0.5 * n1 + n2
    return s


def _smooth_flags(v: list[bool]) -> list[bool]:
    out = list(v)
    for i in range(1, len(v) - 1):
        if v[i - 1] == v[i + 1] != v[i]:
            out[i] = v[i - 1]
    return out


def _compute_closure(f: TrackFeatures) -> np.ndarray:
    """Per-bar phrase-completion score (1-based index): high when a hook/drop/phrase resolves cleanly entering bar b."""
    n = f.n_bars
    c = np.zeros(n + 2)
    if n < 4:
        return c
    B = f.bars
    s = f.strength
    ph_starts = {int(round(p["start"])) for p in f.phrases if p.get("start") is not None}
    fills = {int(round(p["start"] + p["bars"])) for p in f.phrases if p.get("fill_at_beat") and p.get("start") is not None}
    for b in range(3, n + 1):
        k = b - 1
        sc = 0.35 * s[b]
        # Energy step-down (chorus/drop finishing into post-drop/verse/outro) is a natural exit
        e_prev = B[max(0, k - 4):k, :2].mean() if k >= 2 else 0.0
        e_next = B[k:min(n, k + 4), :2].mean()
        if e_prev - e_next >= 0.22:
            sc += 0.45
        # Self-similarity boundary: previous 4 bars look homogenous, next 4 bars change pattern
        if k >= 4 and k + 4 <= n:
            v1 = B[k - 4:k].mean(0)
            v2 = B[k:k + 4].mean(0)
            norm = (np.linalg.norm(v1) * np.linalg.norm(v2)) or 1.0
            dissim = 1.0 - float(np.dot(v1, v2) / norm)
            sc += 0.6 * np.clip(dissim, 0.0, 1.0)
        if b in ph_starts:
            sc += 0.3
        if b in fills or f.is_break(b - 1):
            sc += 0.25
        c[b] = sc
    return c


def _classify_groove(beats: np.ndarray, micro: np.ndarray, beat: np.ndarray, bpm: float) -> tuple[str, list[float]]:
    """Classify rhythmic drum feel from 150 fps beat-position onset profiles."""
    kicks = [[] for _ in range(4)]
    snares = [[] for _ in range(4)]
    for pos, m, b in zip(beats, micro, beat):
        if b[0] < 0.25 and m[MIC_KICK] < 0.15:
            continue
        idx = int(pos - 1) % 4
        kicks[idx].append(float(m[MIC_KICK]))
        snares[idx].append(float(m[MIC_SNARE]))
    kp = np.array([np.mean(x) if x else 0.0 for x in kicks])
    sp = np.array([np.mean(x) if x else 0.0 for x in snares])
    mx = float(kp.max()) if kp.max() > 0 else 1.0
    norm_k = (kp / mx).round(2).tolist()
    if kp.max() <= 0.05:
        return "pop_groove", [1.0, 1.0, 1.0, 1.0]
    # 4-on-the-floor: kicks hit consistently across all 4 beats
    if kp.min() / mx >= 0.58:
        return "four_on_floor", norm_k
    # Half-time (trap / dubstep / melodic bass): strong kick on 1, backbeat snare on 3, weaker kicks on 2 & 4
    if bpm >= 122 and kp[0] >= 1.35 * max(kp[1], kp[3], 1e-6) and sp[2] >= 1.1 * max(sp[0], 1e-6):
        return "half_time", norm_k
    # Breakbeat / DnB / UKG: syncopated kick (weak on beat 3, snare strong on 2 and 4)
    if bpm >= 126 and kp[2] < 0.65 * kp[0] and min(sp[1], sp[3]) > 1.08 * sp[0]:
        return "breakbeat", norm_k
    return "pop_groove", norm_k


def _derive_edm_anatomy(f: TrackFeatures) -> tuple[np.ndarray, list[str], list[dict]]:
    """Compute per-bar (arousal, valence, tension) and label EDM structural sections."""
    n = f.n_bars
    if n == 0:
        return np.zeros((0, 3)), [], []
    B = f.bars
    M = f.micro_bars
    rms = f.raw_rms if f.raw_rms is not None and len(f.raw_rms) == n else B[:, :3].mean(1) * 0.7
    voc_s = f.vocal_sustained if f.vocal_sustained is not None and len(f.vocal_sustained) == n else B[:, 3]

    # Mode & bank biases for emotional valence (euphoric/bright vs dark/heavy)
    is_major = 1.0 if (f.camelot or "").endswith("B") else (0.35 if (f.camelot or "").endswith("A") else 0.5)
    bank_bias = {"vivid": 0.12, "warm": 0.08, "cool": 0.05, "hot": 0.06, "club1": -0.1, "club2": -0.08}.get(f.bank or "", 0.0)

    emo = np.zeros((n, 3))
    for i in range(n):
        lo, mi, hi, vo = B[i]
        kick, sub, snare, flux = M[i]
        # Arousal: perceived dancefloor impact (cross-track loudness + low/mid body + kick punch + rhythmic flux)
        arousal = 0.30 * rms[i] + 0.28 * np.clip(0.6 * lo + 0.4 * mi, 0, 1) + 0.25 * kick + 0.17 * flux
        # Valence: bright/euphoric/uplifting (1.0) vs dark/subby/aggressive (0.0)
        tot = lo + mi + hi + 0.05
        bright = (0.45 * mi + 0.85 * hi) / tot
        val = 0.42 * np.clip(bright, 0, 1) + 0.25 * is_major + 0.18 * np.clip(voc_s[i], 0, 1) - 0.15 * max(0.0, sub - mi) + bank_bias + 0.15
        emo[i, EMO_AROUSAL] = np.clip(arousal, 0.0, 1.0)
        emo[i, EMO_VALENCE] = np.clip(val, 0.0, 1.0)

    # Tension curve: climbs across builds/risers where highs+flux rise while bass is withheld
    for b in range(1, n + 1):
        i = b - 1
        lo, mi, hi, _ = B[i]
        flux = M[i, MIC_FLUX]
        ph = (f.rows[i][ROW_PHRASE] or "")
        up_bonus = 0.25 if ph.startswith("Up") else 0.0
        # Look forward up to 8 bars for an upcoming drop
        rs4 = f.riser_score(min(n, b + 4), 4) if b + 4 <= n else 0.0
        rs8 = f.riser_score(min(n, b + 8), 8) if b + 8 <= n else 0.0
        withheld = max(0.0, 0.75 - lo)
        tens = 0.35 * max(rs4, rs8) + 0.25 * withheld * (0.5 * hi + 0.5 * flux) + up_bonus
        if f.is_break(b):
            tens = max(tens, 0.85)
        emo[i, EMO_TENSION] = np.clip(tens, 0.0, 1.0)

    # Bar-by-bar structural role classification
    roles: list[str] = []
    p75_ar = float(np.percentile(emo[:, EMO_AROUSAL], 72)) if n >= 8 else 0.55
    for b in range(1, n + 1):
        i = b - 1
        lo, mi, hi, vo = B[i]
        kick, sub, _, flux = M[i]
        ph = (f.rows[i][ROW_PHRASE] or "")
        bass_on = bool(f.rows[i][ROW_BASS])
        voc_on = voc_s[i] >= 0.4 or bool(f.rows[i][ROW_VOC])

        # Check 1-2 bar pre-drop hook / break right before a big bass jump
        if b < n and lo < 0.28 and (f.bass_up(b + 1) >= 0.32 or (b + 2 <= n and lo < 0.25 and f.bass_up(b + 2) >= 0.32)):
            roles.append("pre_drop_hook")
            continue
        # Early cold vocal / motif pickup (bars 1..8 with no kick/bass)
        if b <= 8 and not bass_on and kick < 0.22 and (voc_on or mi >= 0.35):
            roles.append("cold_vocal_pickup")
            continue
        # Early percussive intro groove
        if (b <= 16 or ph.startswith("Intro")) and not voc_on and lo < 0.65 and emo[i, EMO_TENSION] < 0.52:
            roles.append("intro_groove")
            continue
        # Late post-drop / outro groove
        if (b > int(n * 0.78) or ph.startswith("Outro")) and not voc_on and emo[i, EMO_AROUSAL] < p75_ar:
            roles.append("post_drop_outro")
            continue
        # High-energy Drop / Payoff Chorus
        if bass_on and (lo >= 0.55 or emo[i, EMO_AROUSAL] >= max(0.50, p75_ar * 0.92)):
            if voc_s[i] >= 0.55 and kick < 0.55:
                roles.append("drop_vocal")
            elif f.groove_type in ("half_time", "breakbeat") or (sub > 0.65 and emo[i, EMO_VALENCE] < 0.46):
                roles.append("drop_heavy")
            elif emo[i, EMO_VALENCE] >= 0.58 and (mi + hi) >= 1.15:
                roles.append("drop_euphoric")
            else:
                roles.append("drop_bigroom")
            continue
        # Riser / Build
        if ph.startswith("Up") or emo[i, EMO_TENSION] >= 0.48 or (not bass_on and flux >= 0.42 and hi >= 0.45):
            roles.append("riser_build")
            continue
        # Emotional Breakdown (bass out, melodic/vocal sustain)
        if not bass_on and (ph in ("Down", "Bridge") or mi >= 0.35 or voc_on):
            roles.append("breakdown_emotion")
            continue
        roles.append("verse")

    # Smooth isolated 1-bar role blips (except intentional 1-bar pre_drop_hook!)
    for i in range(1, n - 1):
        if roles[i] != "pre_drop_hook" and roles[i - 1] == roles[i + 1] != roles[i]:
            roles[i] = roles[i - 1]

    # Collapse contiguous runs into EDM sections with emotion summaries
    sections: list[dict] = []
    for b in range(1, n + 1):
        r = roles[b - 1]
        if sections and sections[-1]["role"] == r:
            sections[-1]["to_bar"] = b
        else:
            sections.append({"role": r, "from_bar": b, "to_bar": b, "start_sec": round(float(f.times[f.db[b - 1]]), 2)})
    for s in sections:
        a, z = s["from_bar"], s["to_bar"]
        s["bars"] = z - a + 1
        ar, va, te = emo[a - 1:z].mean(0)
        s["arousal"] = round(float(ar), 3)
        s["valence"] = round(float(va), 3)
        s["tension"] = round(float(te), 3)
        s["vocal_pct"] = int(round(f.win(a, z + 1, ROW_VOCAL)))
    return emo, roles, sections


def _extract_grid_precision(times: np.ndarray, beats: np.ndarray, db: np.ndarray, on: np.ndarray,
                            w: np.ndarray, voc: np.ndarray, vfps: float) -> tuple[float, float, float, np.ndarray]:
    """Compute (lag_ms, iqr_ms, drift_ms, pickup_ms_per_bar) directly from 150 fps PWV7 & PVDI."""
    low_on = on[:, 0]
    thr = 0.25 * float(np.percentile(low_on, 99)) if len(low_on) else 0.0
    lags = []
    win = 9  # +-60 ms around grid beat
    if thr > 0:
        for bt in times:
            fr = int(round(bt * WAVE_FPS))
            if fr - win < 0 or fr + win + 1 > len(low_on):
                continue
            seg = low_on[fr - win:fr + win + 1]
            j = int(np.argmax(seg))
            if seg[j] >= thr:
                lags.append((j - win) * 1000.0 / WAVE_FPS)
    if len(lags) >= 16:
        arr = np.array(lags, float)
        lag_ms = round(float(np.median(arr)), 1)
        iqr_ms = round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 1)
        q = max(8, len(arr) // 4)
        drift_ms = round(float(np.median(arr[-q:]) - np.median(arr[:q])), 1)
    else:
        lag_ms = iqr_ms = drift_ms = 0.0

    # Vocal / hook pickup detector before each bar's downbeat (anacrusis protection)
    nb = len(db)
    pickup_ms = np.zeros(nb, float)
    beat_sec = float(np.median(np.diff(times))) if len(times) > 1 else 0.5
    lookback_sec = min(1.0, 2.0 * beat_sec)
    lb_frames = max(3, int(round(lookback_sec * WAVE_FPS)))
    for bi, dbi in enumerate(db):
        t0 = float(times[dbi])
        f0 = int(round(t0 * WAVE_FPS))
        if f0 < lb_frames + 6 or f0 + 8 >= len(w):
            continue
        # Only shift earlier if the bar BEFORE the pickup is quiet (drumless break or silence)
        quiet_before = w[max(0, f0 - lb_frames - 15):max(1, f0 - lb_frames), :2].mean() < 0.18
        if not quiet_before:
            continue
        # Check if PVDI voice or mid/high attack rises clearly inside [-lookback_sec, -35 ms]
        if len(voc) and vfps > 0:
            v_quiet = voc[max(0, int((t0 - lookback_sec - 0.25) * vfps)):max(1, int((t0 - lookback_sec) * vfps))]
            v_pre = voc[max(0, int((t0 - lookback_sec) * vfps)):max(1, int(t0 * vfps))]
            if (not len(v_quiet) or (v_quiet >= 2).mean() < 0.1) and len(v_pre) and (v_pre >= 3).any():
                first_idx = int(np.argmax(v_pre >= 3))
                lead_s = (len(v_pre) - first_idx) / vfps + 0.035  # 35 ms consonant breath margin
                pickup_ms[bi] = -round(min(lookback_sec, lead_s) * 1000.0, 1)
                continue
        # Also catch crisp non-vocal stab/word attack just 35..140 ms ahead of bar 1 after silence
        tight = max(3, int(round(0.14 * WAVE_FPS)))
        seg_pre = w[f0 - tight:f0, 1:].sum(1)
        if seg_pre.max() > 0.45 and w[f0 - tight - 8:f0 - tight, :3].sum(1).mean() < 0.12:
            idx = int(np.argmax(seg_pre > 0.30))
            pickup_ms[bi] = -round((tight - idx + 2) * 1000.0 / WAVE_FPS, 1)
    return lag_ms, iqr_ms, drift_ms, pickup_ms


def _piecewise_phase(beat: np.ndarray, db: np.ndarray, W_vec: np.ndarray) -> list[dict]:
    """Detect mid-track beat-phase shifts (e.g. a 2-beat fakeout flipping real bars onto beat 3 from bar K onward)."""
    nb = len(db)
    if nb < 28:
        return []
    bars_arr = np.array([beat[i:i + 4].mean(0) for i in db])
    s = strength(bars_arr)
    # Find beat offset (-3..3) at every genuine strong section change
    events: list[tuple[int, int]] = []
    for b in range(3, nb - 2):
        if s[b] < 0.6:
            continue
        k0 = int(db[b - 1])
        best = None
        for off in range(-3, 4):
            k = k0 + off
            if k < 2 or k + 2 >= len(beat):
                continue
            v = float((np.abs(beat[k:k + 2].mean(0) - beat[k - 2:k].mean(0)) * W_vec).sum())
            if best is None or v > best[0]:
                best = (v, off % 4)
        if best is not None:
            events.append((b, best[1]))
    if len(events) < 4:
        return []
    # Check if early section changes are aligned (phase 0) while from some bar onward >=3 consecutive changes share a non-zero phase
    best_seg: Optional[tuple[float, dict]] = None
    for split_i in range(1, len(events) - 2):
        before = [ph for _, ph in events[:split_i]]
        after = events[split_i:]
        if len(after) < 3 or before.count(0) < max(1, int(round(0.6 * len(before)))):
            continue
        ph_counts = [sum(1 for _, ph in after if ph == p) for p in range(4)]
        best_p = int(np.argmax(ph_counts))
        ratio = ph_counts[best_p] / len(after)
        if best_p != 0 and after[0][1] == best_p and ph_counts[best_p] >= 3 and ratio >= 0.75:
            off = {1: 1, 2: -2, 3: -1}[best_p]
            cand = {
                "from_bar": after[0][0], "to_bar": nb, "beat_offset": off,
                "confidence": "high" if (best_p == 2 and ratio >= 0.80) or ratio >= 0.90 else "medium",
            }
            score_seg = ratio + 0.02 * ph_counts[best_p]
            if best_seg is None or score_seg > best_seg[0]:
                best_seg = (score_seg, cand)
    return [best_seg[1]] if best_seg else []


def compute(track_id: str, bpm: float, times, beats, wave, voc, vfps: float, length: float,
            phrases: list[dict], **meta: Any) -> TrackFeatures:
    """Build TrackFeatures (including 150 fps micro-rhythm & EDM anatomy) from raw analysis arrays.

    times/beats: beat grid; wave: (frames, 3) uint8 PWV7 at 150 fps; voc: PVDI bytes (0-4) at vfps;
    phrases: [{name, start (fractional bar), bars, kind?, fill_at_beat?}].
    """
    t = np.asarray(times, float); bt = np.asarray(beats, int)
    wave = np.asarray(wave, float).reshape(-1, 3) if wave is not None and len(wave) else np.zeros((1, 3))
    v = np.asarray(voc if voc is not None else [], dtype=np.uint8)
    warnings = list(meta.pop("warnings", []))
    if len(t) < 8:
        raise ValueError(f"track {track_id}: beat grid too short ({len(t)} beats)")

    # Un-normalised 95th-percentile reference (preserved for true cross-track loudness comparison)
    raw_ref = np.percentile(wave, 95, axis=0)
    raw_p95 = [float(x) for x in raw_ref]
    ref = raw_ref.copy(); ref[ref <= 0] = 1.0
    w = wave / ref

    # 150 fps smoothed per-band onset strength (separates kicks/snares from sustained pads)
    kern = np.ones(3) / 3.0
    sm = np.column_stack([np.convolve(w[:, c], kern, mode="same") for c in range(3)]) if len(w) >= 3 else w.copy()
    on = np.clip(np.diff(sm, axis=0, prepend=sm[:1]), 0.0, None)
    k99 = float(np.percentile(on[:, 0], 99.2)) if len(on) else 1.0
    sh99 = float(np.percentile(on[:, 1] + on[:, 2], 99.2)) if len(on) else 1.0
    fl95 = float(np.percentile(on.sum(1), 96.0)) if len(on) else 1.0
    k99 = k99 if k99 > 1e-6 else 1.0
    sh99 = sh99 if sh99 > 1e-6 else 1.0
    fl95 = fl95 if fl95 > 1e-6 else 1.0

    # Sustained lead vocal mask (PVDI >= 3 sustained across >= ~0.45s, filtering out brief chops)
    voc_sust_mask = np.zeros(len(v), float)
    if len(v):
        min_hops = max(2, int(round(0.45 * max(vfps, 1.0))))
        raw_hi = (v >= 3).astype(int)
        run = 0
        for idx_v in range(len(raw_hi)):
            if raw_hi[idx_v]:
                run += 1
            else:
                if run >= min_hops:
                    voc_sust_mask[idx_v - run:idx_v] = 1.0
                run = 0
        if run >= min_hops:
            voc_sust_mask[len(raw_hi) - run:] = 1.0

    ends = np.append(t[1:], t[-1] + (t[-1] - t[-2]))
    beat = []
    micro = []
    n_frames = len(w)
    for t0, t1 in zip(t, ends):
        i0, i1 = int(t0 * WAVE_FPS), max(int(t1 * WAVE_FPS), int(t0 * WAVE_FPS) + 1)
        seg = w[i0:i1]
        vs = v[int(t0 * vfps):max(int(t1 * vfps), int(t0 * vfps) + 1)] if len(v) else v
        bands = list(seg.mean(0)) if len(seg) else [0.0, 0.0, 0.0]
        beat.append(bands + [float((vs >= 2).mean()) if len(vs) else 0.0])

        # 150 fps transient window around exact beat attack (+-4 frames = +-27 ms)
        fc = int(round(t0 * WAVE_FPS))
        w0, w1 = max(0, fc - 4), min(n_frames, fc + 5)
        kick_p = float(on[w0:w1, 0].max() / k99) if w1 > w0 else 0.0
        snare_p = float((on[w0:w1, 1] + on[w0:w1, 2]).max() / sh99) if w1 > w0 else 0.0
        sub_s = float(np.percentile(seg[:, 0], 25)) if len(seg) else 0.0
        flux_b = float(on[i0:min(n_frames, i1)].sum(1).mean() / fl95) if min(n_frames, i1) > i0 else 0.0
        micro.append([np.clip(kick_p, 0, 1), np.clip(sub_s, 0, 1), np.clip(snare_p, 0, 1), np.clip(flux_b, 0, 1)])

    beat_arr = np.array(beat, float)
    micro_arr = np.array(micro, float)
    db = np.where(bt == 1)[0]

    # per-bar map (barmap.bar_map compatible) + un-normalised bar loudness & sustained vocal
    starts = [float(t[j]) for j in db]
    bar_ends = starts[1:] + [float(length or (starts[-1] + 2))]
    raw_bands, raw_voc, raw_rms, voc_sust = [], [], [], []
    for t0, t1 in zip(starts, bar_ends):
        seg = wave[int(t0 * WAVE_FPS):max(int(t1 * WAVE_FPS), int(t0 * WAVE_FPS) + 1)]
        mean3 = seg.mean(0) if len(seg) else np.zeros(3)
        raw_bands.append(mean3)
        raw_rms.append(float(np.clip((0.45 * mean3[0] + 0.35 * mean3[1] + 0.20 * mean3[2]) / 220.0, 0.0, 1.0)))
        if len(v):
            iv0, iv1 = int(t0 * vfps), max(int(t1 * vfps), int(t0 * vfps) + 1)
            vseg = v[iv0:iv1]
            raw_voc.append(float((vseg >= 2).mean() * 100) if len(vseg) else 0.0)
            sseg = voc_sust_mask[iv0:min(len(voc_sust_mask), iv1)]
            voc_sust.append(float(sseg.mean()) if len(sseg) else 0.0)
        else:
            voc_sust.append(0.0)
    arr = np.vstack(raw_bands) if raw_bands else np.zeros((1, 3))
    bref = np.percentile(arr, 95, axis=0); bref[bref <= 0] = 1
    bands = np.clip(arr / bref * 100, 0, 100).round().astype(int)

    def phrase_at(bar: int) -> Optional[str]:
        for p in phrases:
            if p["start"] is not None and p["start"] <= bar < p["start"] + p["bars"]:
                return p["name"]
        return None

    rows = []
    for i, t0 in enumerate(starts):
        rows.append([i + 1, round(t0, 2), phrase_at(i + 1), int(bands[i][0]), int(bands[i][1]), int(bands[i][2]),
                     int(round(raw_voc[i])) if raw_voc else 0])
    bass = _smooth_flags([r[ROW_LOW] >= BASS_ON for r in rows])
    vocal = _smooth_flags([r[ROW_VOCAL] >= VOCAL_ON for r in rows])
    for r, b_, v_ in zip(rows, bass, vocal):
        r += [int(b_), int(v_)]
    if not len(v):
        warnings.append("no vocal detection data (PVDI)")

    groove_type, beat_prof = _classify_groove(bt, micro_arr, beat_arr, float(bpm))
    lag_ms, iqr_ms, drift_ms, pickup_ms = _extract_grid_precision(t, bt, db, on, w, v, vfps)
    pw_phase = _piecewise_phase(beat_arr, db, W)

    return TrackFeatures(
        id=str(track_id), bpm=float(bpm), times=t, beats=bt, beat=beat_arr, db=db, rows=rows,
        phrases=phrases, warnings=warnings, length=float(length or 0),
        micro=micro_arr, raw_p95=raw_p95, raw_rms=np.array(raw_rms, float),
        vocal_sustained=np.array(voc_sust, float), pickup_ms=pickup_ms,
        groove_type=groove_type, beat_profile=beat_prof,
        grid_lag_ms=lag_ms, grid_iqr_ms=iqr_ms, grid_drift_ms=drift_ms,
        piecewise_phase=pw_phase, **meta,
    )


# ----------------------------------------------------------------------------- detectors
def grid_phase_scores(f: TrackFeatures, top: int = 6) -> list[float]:
    """Mean of the `top` biggest bar-to-bar changes if bars started o beats after the grid's downbeat."""
    e = f.beat; res = []
    for o in range(4):
        idx = f.db + o; idx = idx[idx + 4 <= len(e)]
        bars = np.array([e[i:i + 4].mean(0) for i in idx])
        diff = np.abs(np.diff(bars, axis=0)).sum(1) if len(bars) > 1 else np.zeros(1)
        res.append(float(np.sort(diff)[::-1][:top].mean()))
    return res


def check_grid(f: TrackFeatures) -> dict:
    """Is the grid's downbeat where the music's sections change, and are beats tight on the kicks?

    Preserves global downbeat phase voting (`suggested_beat_offset`) while adding 150 fps kick
    lag (`lag_ms`), tempo drift (`drift_ms`), and mid-song `piecewise_offsets` (for 2-beat fakeouts).
    """
    sc = grid_phase_scores(f)
    best = int(np.argmax(sc))
    margin = sc[best] / sc[0] if sc[0] > 0 else float("inf")
    offs = [f.change_beat(b) for b in range(3, f.n_bars - 2) if f.strength[b] >= 0.6]
    votes = {o: offs.count(o) for o in set(offs)}
    phase_votes = [sum(v for o, v in votes.items() if o % 4 == ph) for ph in range(4)]
    n = sum(phase_votes)
    vbest = int(np.argmax(phase_votes))
    by_votes = (vbest != 0 and n >= 6 and phase_votes[vbest] >= 0.5 * n
                and phase_votes[vbest] >= 2.5 * max(1, phase_votes[0]))
    suspicious = by_votes and (best == vbest or margin < 1.15)
    phase = vbest
    offset = {0: 0, 1: 1, 2: -2, 3: -1}[phase] if suspicious else 0
    confidence = "high" if suspicious and phase == 2 and best == 2 else ("medium" if suspicious else None)
    notes = []
    if suspicious and phase == 3:
        notes.append("changes land one beat early: often a vocal pickup or fill before the 1 rather than a bad grid; check by ear")
    if not suspicious and f.piecewise_phase:
        seg = f.piecewise_phase[0]
        notes.append(f"mid-track phase shift: bars {seg['from_bar']}-{seg['to_bar']} sit {seg['beat_offset']} beat(s) from the grid (likely a 2-beat pre-drop fakeout)")
    if abs(f.grid_drift_ms) >= 25:
        notes.append(f"beat grid drifts by {f.grid_drift_ms:+.0f} ms across the track; consider dynamic beat-grid analysis in rekordbox")
    elif abs(f.grid_lag_ms) >= 35 and f.grid_iqr_ms <= 30:
        notes.append(f"kicks sit {f.grid_lag_ms:+.0f} ms from rekordbox's grid lines")
    note = "; ".join(notes) if notes else None
    return {
        "phase_scores": [round(x, 3) for x in sc],
        "best_phase": best,
        "margin": round(margin, 2) if margin != float("inf") else None,
        "change_beat_votes": {str(k): v for k, v in sorted(votes.items())},
        "phase_votes": phase_votes,
        "suspicious": bool(suspicious),
        "confidence": confidence,
        "note": note,
        "suggested_beat_offset": offset,
        "lag_ms": f.grid_lag_ms,
        "iqr_ms": f.grid_iqr_ms,
        "drift_ms": f.grid_drift_ms,
        "kick_by_beat": f.beat_profile,
        "groove_type": f.groove_type,
        "piecewise_offsets": f.piecewise_phase,
        "advice": ("grid looks right" if not suspicious else
                   f"sections change on beat {phase + 1} of the grid's bars: the downbeat is probably "
                   f"{abs(offset)} beat(s) {'late' if offset < 0 else 'early'}. Fix it in rekordbox's grid edit, "
                   f"or record set_grid_fix(beat_offset={offset}) so cues land on the real bar."),
    }


def find_drops(f: TrackFeatures, top: int = 6, min_bar: int = 5) -> list[dict]:
    """Landing candidates: bars where the sound changes hard and the bass comes in, best first.

    Enriched with EDM drop subtype, 150 fps kick punch, preceding riser span, pre-drop vocal/silence
    callout detection, and phrase closure bar.
    """
    s = f.strength; out = []
    for b in range(max(2, min_bar), f.n_bars - 7):
        up = f.bass_up(b)
        score = s[b] + 1.5 * max(0.0, up)
        if score < 0.3:
            continue
        if b > 2 and s[b - 1] > s[b] and s[b - 1] + 1.5 * max(0.0, f.bass_up(b - 1)) > score:
            continue
        if b + 1 < len(s) and s[b + 1] + 1.5 * max(0.0, f.bass_up(b + 1)) > score:
            continue
        notes = []
        if f.is_break(b - 1):
            notes.append(f"bar {b - 1} is a 1-bar break; the drop is {b}, not the break")
        if f.is_break(b):
            notes.append(f"bar {b} itself is a break; check {b + 1}")
        cb = f.change_beat(b)
        if cb:
            notes.append(f"the biggest change is {abs(cb)} beat(s) {'after' if cb > 0 else 'before'} the downbeat")
        callout, c_bars = f.is_pre_drop_callout(b)
        if callout and not f.is_break(b - 1):
            notes.append(f"{c_bars}-bar pre-drop hook/fakeout right before bar {b}")
        kick_p = round(f.kick_win(b, min(f.n_bars + 1, b + 4)), 2)
        riser8 = round(f.riser_score(b, 8), 2)
        sec = f.section_at(b)
        closure_bar = sec["to_bar"] + 1 if sec and sec["role"] in DROP_ROLES else min(f.n_bars, b + 16)
        role = f.role(b)
        drop_type = role.replace("drop_", "") if role.startswith("drop_") else ("vocal" if f.row(b)[ROW_VOCAL] >= 50 else "groove")
        row = f.row(b)
        out.append({
            "bar": b, "time": round(float(f.times[f.db[b - 1]]), 2), "score": round(float(score), 3),
            "bass_up": round(float(up), 2), "phrase": row[ROW_PHRASE], "vocal": row[ROW_VOCAL],
            "drop_type": drop_type, "kick_punch": kick_p, "riser_score": riser8,
            "pre_drop_callout": callout, "closure_bar": closure_bar,
            "confidence": round(float(min(1.0, score / 1.5)), 2), "notes": notes,
        })
    out.sort(key=lambda d: -d["score"])
    return out[:top]


# ----------------------------------------------------------------------------- library IO
def raw_tags(path: Path) -> dict[str, tuple[bytes, bytes]]:
    """{tag: (header, body)} for every tag in an ANLZ file, including ones pyrekordbox skips."""
    b = path.read_bytes()
    i = struct.unpack(">I", b[4:8])[0]
    out: dict[str, tuple[bytes, bytes]] = {}
    while i + 12 <= len(b):
        name = b[i:i + 4].decode("latin1")
        h, n = struct.unpack(">II", b[i + 4:i + 12])
        if n <= 0:
            break
        out.setdefault(name, (b[i:i + h], b[i + h:i + n]))
        i += n
    return out


def _source_key(d: Optional[Path]) -> str:
    if d is None or not d.exists():
        return "none"
    parts = []
    for p in sorted(d.iterdir()):
        if p.suffix.upper() in (".DAT", ".EXT", ".2EX"):
            st = p.stat()
            parts.append(f"{p.suffix}:{st.st_size}:{int(st.st_mtime)}")
    return "|".join(parts)


ENCRYPTED_PREFIX = "$A7:"


def streaming_ref(path: Optional[str]) -> Optional[tuple[str, str]]:
    """('spotify', id) / ('soundcloud', id) ... for a streamed track's FolderPath, else None."""
    if not path or ":" not in path or "/" in path.split(":", 1)[0] or "\\" in path[:3]:
        return None
    parts = path.split(":")
    if len(parts) >= 3 and parts[0].isalpha() and len(parts[0]) > 1:
        return parts[0].lower(), parts[-1]
    return None


def display_name(title: Optional[str], artist: Optional[str], path: Optional[str]) -> tuple[str, str]:
    """rekordbox stores some streaming services' titles encrypted ($A7:v1:...). Show something readable;
    `Engine.resolve_names` can fetch the real ones."""
    t, a = title or "", artist or ""
    ref = streaming_ref(path)
    if t.startswith(ENCRYPTED_PREFIX):
        t = f"{ref[0].title()} track {ref[1][:8]}" if ref else "encrypted title"
    if a.startswith(ENCRYPTED_PREFIX):
        a = ""
    return t, a


def extract(lib, c) -> TrackFeatures:
    """Read one rekordbox track (rbcore.Library + DjmdContent) into TrackFeatures."""
    from .. import rbcore
    a = lib.analysis(c)
    g = a["grid"]
    if not g:
        raise ValueError(f"track {c.ID} has no beat grid: {a['warnings']}")
    d = lib._anlz_dir(c)
    tags = raw_tags(d / "ANLZ0000.2EX") if d and (d / "ANLZ0000.2EX").exists() else {}
    warnings = list(a["warnings"])
    if "PWV7" in tags:
        wave = np.frombuffer(tags["PWV7"][1], np.uint8).reshape(-1, 3)
    else:
        wave = None
        warnings.append("no 3-band waveform (PWV7); re-analyse the track in rekordbox 6.6+")
    voc, vfps = None, 1.0
    if "PVDI" in tags:
        hdr, body = tags["PVDI"]
        hop, sr = struct.unpack(">IH", hdr[12:18])
        voc, vfps = np.frombuffer(body, np.uint8), sr / hop
    key = c.Key.ScaleName if c.Key else None
    title, artist = display_name(c.Title, c.ArtistName, c.FolderPath)
    phrases = [dict(name=p["name"], start=p["start_bar"], bars=p["bars"],
                    kind=p.get("kind"), fill_at_beat=p.get("fill_at_beat")) for p in a["phrases"]]
    return compute(str(c.ID), (c.BPM or 0) / 100.0, g["_times"], g["_beats"], wave, voc, vfps, float(c.Length or 0),
                   phrases, title=title, artist=artist, key=key, camelot=rbcore.camelot(key),
                   mood=a.get("mood"), bank=a.get("bank"), folder_path=c.FolderPath, warnings=warnings)


def load(lib, store, track_id: str, refresh: bool = False) -> TrackFeatures:
    """Features for a library track, from the store's cache when the analysis files haven't changed."""
    c = lib.content(track_id)
    key = _source_key(lib._anlz_dir(c))
    f: Optional[TrackFeatures] = None
    if store is not None and not refresh:
        hit = store.get_analysis(str(track_id), key, ANALYSIS_VERSION)
        if hit:
            f = TrackFeatures.from_json(hit)
    if f is None:
        f = extract(lib, c)
        if store is not None:
            store.put_analysis(str(track_id), key, ANALYSIS_VERSION, f.to_json())
    # Attach cached Tier-2 deep audio/lyric metadata automatically when present in the store
    if store is not None:
        row = store.q1("SELECT data FROM track_deep WHERE track_id=?", (str(track_id),))
        if row and row.get("data"):
            import json
            try:
                f.deep = json.loads(row["data"])
            except Exception:
                pass
    return f
