"""Transition techniques: what each one is, difficulty tier, and beginner-friendly knob-clock scripts."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Technique:
    key: str
    name: str
    family: str          # blend | fx | cut  (fx = cut/anthem family performed with an effect)
    how: str
    out_word: str = ""   # label on the OUT DONE cue for cut-family moves
    difficulty: int = 1  # 1 = beginner-proof, 2 = intermediate, 3 = pro dexterity


TECHNIQUES: dict[str, Technique] = {t.key: t for t in [
    Technique("vocalover", "Vocal over", "blend",
              "A's chorus keeps singing over B's bassless build. Bring B in with LOW at 7 o'clock; on OUT DONE snap B's LOW to 12 o'clock and pull A.",
              difficulty=2),
    Technique("handoff", "Vocal handoff", "blend",
              "A is instrumental here while B's vocal starts on top. Ride B's fader up early (LOW at 7 o'clock), swap bass and pull A on OUT DONE.",
              difficulty=2),
    Technique("bassswap", "Bass swap", "blend",
              "Classic club EQ blend (8 or 16 bars). Start B with LOW at 7 o'clock; on the OUT DONE 1-beat turn A's LOW to 7, B's LOW to 12, and fade A out.",
              difficulty=1),
    Technique("filter", "Filter ride", "fx",
              "Start B with FILTER at 2 o'clock (high-passed) and sweep smoothly to 12 o'clock across the blend while sweeping A's FILTER to 10 o'clock (low-passed).",
              difficulty=2),
    Technique("tease", "Intro tease", "blend",
              "Zero-EQ beginner blend: B's build already has no bass, so just press Play on OUT START and pull A's fader on OUT DONE as B's drop slams in.",
              difficulty=1),
    Technique("doubledrop", "Double drop", "blend",
              "Both drops lock together in key: keep A's LOW at 8 o'clock (mids/highs punching) while B carries the sub-bass at 12 o'clock.",
              difficulty=3),
    Technique("dropswap", "Drop swap", "cut",
              "Festival signature move: let A's riser and snare roll build maximum tension, then on OUT DONE slam A's fader down and hit Play on B's drop on the 1.",
              "DROP SWAP", difficulty=1),
    Technique("fakeout", "Pre-drop hook switch", "cut",
              "Cut A cleanly so B's dry pre-drop vocal/callout shouts alone in the gap right before B's bass drops.",
              "HOOK SWITCH", difficulty=1),
    Technique("wordloop", "Word loop pad -> Cut", "cut",
              "Tap Saved Loop Pad E on A's hook word to beat-loop it live on your board (4-5 hits), then slam Pad A on Deck 2 on the 1 and cut Deck 1.",
              "WORD LOOP", difficulty=1),
    Technique("anthem", "Anthem breakdown", "fx",
              "Click 1/2-beat Echo (or Reverb) on A as its drop finishes, pull A on OUT DONE, and let B's emotional vocal/melodic breakdown take over.",
              "ECHO -> ANTHEM", difficulty=1),
    Technique("echo", "Echo out", "fx",
              "Engage Beat Echo at 1/2 beat on A's last bar, pull A's fader on OUT DONE, and start B on the 1 at its own tempo (tail covers the switch).",
              "ECHO OUT", difficulty=1),
    Technique("wash", "Reverb wash", "fx",
              "Turn Reverb to 2 o'clock on A's final bar, pull A's fader on OUT DONE, and let the atmospheric tail ring over B's entry.",
              "WASH OUT", difficulty=1),
    Technique("roll", "Loop roll", "fx",
              "Roll A's build/outro: 1 -> 1/2 -> 1/4 beat across the last 2-4 bars with gentle high-pass, then release into B on the 1.",
              "ROLL OUT", difficulty=3),
    Technique("cut", "Drop cut", "cut",
              "Clean fader cut on the downbeat with Quantize ON: A out and B in on the exact same 1.",
              "CUT", difficulty=1),
    Technique("brake", "Vinyl brake", "cut",
              "Tap Vinyl Brake / Tempo spin-down on A one beat before OUT DONE, then slam B's hook on the next 1.",
              "BRAKE", difficulty=2),
    Technique("stop", "Dead stop", "cut",
              "Pull A for one full beat of dramatic festival silence, then slam B's drop on the 1. Used at most once per set.",
              "DEAD STOP", difficulty=1),
]}


def options(family: str, a_vocal: float, b_vocal: float, b_bass: float, bpm_delta: float,
            archetype: str = "", a_riser: float = 0.0, skill_level: str = "intermediate") -> list[str]:
    """Techniques that suit a transition, best first (before variety & allowed-list filtering)."""
    if family == "blend":
        if a_vocal >= 50 and b_vocal < 45:
            out = ["vocalover", "bassswap", "filter"]
        elif a_vocal < 45 and b_vocal >= 50:
            out = ["handoff", "filter", "bassswap"]
        elif a_vocal < 45 and b_vocal < 45:
            out = (["tease"] if b_bass < 0.45 else []) + ["bassswap", "filter", "doubledrop"]
        else:
            out = ["filter", "bassswap"]
    else:
        # Cut / FX family — adapt to EDM tension archetype when available
        if archetype == "pre_drop_vocal":
            out = ["fakeout", "echo", "cut"]
        elif archetype == "drop_swap" and a_riser >= 0.48:
            out = ["dropswap", "roll", "cut", "echo"]
        elif archetype in ("breakdown_anthem", "cold_vocal_pickup"):
            out = ["anthem", "wash", "echo", "cut"]
        elif abs(bpm_delta) >= 15:
            out = ["brake", "echo", "dropswap", "cut"]
        elif a_vocal >= 50:
            out = ["echo", "wash", "anthem", "roll", "cut"]
        else:
            out = ["roll", "dropswap", "cut", "echo", "wash"]

    if skill_level == "beginner":
        # Push difficulty-3 manual moves behind beginner-proof equivalents unless nothing else fits
        easy = [k for k in out if TECHNIQUES[k].difficulty <= 2]
        hard = [k for k in out if TECHNIQUES[k].difficulty > 2]
        return easy + hard
    return out


def deck_steps(tech: str, family: str, overlap: int, a_title: str, b_title: str, a_out_start: int, a_out_done: int,
               b_in: int, b_land: int, bpm_a: float, bpm_b: float, has_safety_loop: bool = False) -> list[str]:
    """Beginner-proof, knob-clock deck instructions for performing or auditioning one transition."""
    t = TECHNIQUES.get(tech) or TECHNIQUES["cut"]
    steps = [
        f"Setup: QUANTIZE ON, MASTER TEMPO ON. Deck 1 playing {a_title} (watch for red OUT START at bar {a_out_start}).",
        f"Deck 2: load {b_title}, cue at Pad A / green IN (bar {b_in}).",
    ]
    if tech == "wordloop":
        steps += [
            f"Leave Deck 2 at {bpm_b:g} BPM (SYNC OFF), EQs at 12 o'clock, channel fader UP (or crossfader centered).",
            f"At Deck 1 OUT START (bar {a_out_start}): hover one finger over Deck 1 Pad E (cyan WORD LOOP) and one over Deck 2 Pad A.",
            f"When {a_title} sings the hook word, tap Pad E to lock the 1-beat vocal loop live on your board (let it hit 4-5 times).",
            f"On Hit #5 -> #6 (Beat 1): slam Deck 2 Pad A ({b_title}) and cut Deck 1's fader to 0!",
        ]
    elif family == "blend":
        eq_prep = ("leave Deck 2 EQs at 12 o'clock (build has no bass!)" if tech == "tease"
                   else ("set Deck 2 LOW to 7 o'clock, FILTER to 2 o'clock (high-pass)" if tech == "filter"
                         else "set Deck 2 LOW knob to 7 o'clock (bass fully cut), MID/HIGH at 12 o'clock"))
        steps += [
            f"Sync Deck 2 to {bpm_a:g} BPM (tap SYNC on Deck 2), {eq_prep}.",
            f"At Deck 1 OUT START (bar {a_out_start}): press Play on Deck 2 and bring Deck 2 fader to 8-9/10 over 2 bars ({overlap}-bar blend).",
            f"Move — {t.name}: {t.how}",
            f"At Deck 1 OUT DONE (bar {a_out_done}): Deck 1 fader to 0 as {b_title} hits its DROP at bar {b_land}!",
        ]
        if abs(bpm_b - bpm_a) >= 1:
            steps.append(f"During the drop/breakdown, gently glide tempo back to {bpm_b:g} BPM (or tap Master on Deck 2).")
    else:
        runup = b_land - b_in
        land_note = (f"starts its {runup}-bar {('vocal/breakdown build' if runup >= 4 else 'pre-drop hook')} at bar {b_in} and drops at bar {b_land}"
                     if runup > 0 else f"slams straight into its DROP at bar {b_land}")
        steps += [
            f"Leave Deck 2 at its native {bpm_b:g} BPM (SYNC OFF), all EQs at 12 o'clock, fader UP (or crossfader ready).",
            f"At Deck 1 OUT START (bar {a_out_start}): hands on Deck 1 FX/fader and Deck 2 Play/Pad A (8-bar countdown).",
            f"Move — {t.name}: {t.how}",
            f"On the 1 of OUT DONE (bar {a_out_done}): trigger Deck 2 ({b_title} {land_note}).",
        ]
    if has_safety_loop:
        steps.append("Safety net: an auto-engaging 4-bar SAFETY LOOP sits at OUT DONE — if you're late, Deck 1 loops cleanly instead of trainwrecking!")
    steps.append("Rate it: drop a GREEN hot cue near A's OUT DONE if it slaps, RED if it needs work, then run collect_ratings.")
    return steps
