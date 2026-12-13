# Planning K-pop and classic EDM shows

Use `kpop_festival` for short plays with room for recognizable intros, full hooks and builds. Existing profiles keep their original planning behavior. Cue ownership and explicit ratings apply to every profile.

## 1. Keep a baseline

Run `audit_set(playlist_id="123")` before changing anything. It records the live order, playlist row IDs, hot and memory cues, owners, analysis fingerprints, strongest detected drops, grid warnings and available transition checks in the local engine database. It never creates a replacement plan. Untracked cues can be hand-set or from other software.

The audit recognizes memory labels starting with IN START, IN DONE, IN followed by a colon, OUT START, OUT DONE, Recognition and Payoff complete. Where timing or overlap is ambiguous it reports uncertainty. Runtime stays unknown if any play or overlap is missing. You can still inspect every raw cue. Estimates use local track time and subtract incoming blend preroll once. Live tempo changes and FX tails can change the result.

Use `list_snapshots()`, `audit_set(snapshot_id=1)`, `list_plans()`, `get_plan(plan_id=2)`, `compare_sets` and `build_show_blocks` offline with the same engine database. Snapshot IDs and plan IDs have separate namespaces. Keep the database private as it includes titles and cue comments.

Large responses from `audit_set`, `get_plan` and `compare_sets` default to ten rows per list. Pass zero-based `offset` and `limit` to page through them. Use the returned snapshot ID when reading subsequent pages of a live audit. The stored snapshot covers the whole show.

## 2. Choose the moments

* `rank_all_drops(track_id="42")` returns the measured impact, preceding build, bass change and sustained energy of each detected candidate. A withdrawal can make a good exit. Impact is a relative score within one edit.
* `find_signature_moments(track_id="42")` returns section and pad evidence. The labels are listening suggestions. Neither a phrase label nor the vocal detector verifies a lyric or crowd familiarity.
* `rank_play_windows(track_id="42", playlist_id="123", limit=5)` returns ranked alternatives, rejected landings and flags. The same settings work on this tool, a saved preference or a planning request.

A play is the interval from entry up to the exit. For example, entering at 29, landing at 61 and leaving at 77 plays the entire 16-bar second drop. The protected end is the earliest legal exit. A cut can start a solo build with zero overlap. A blend starts the incoming build under the outgoing track.

Use `set_window_preference` with this example payload to remember one decision for a single playlist. Replace the example IDs with IDs from your crate.

```json
{
  "playlist_id": "123",
  "track_id": "42",
  "settings": {
    "kind": "kpop",
    "role": "recognition",
    "entry": 20.5,
    "recognition": 21,
    "landing": 29,
    "protected_end": 45,
    "exit": 61,
    "offsets": {"entry": -0.08}
  }
}
```

Bars start at one. In 4/4, bar 20.5 means bar 20 beat 3. Each event supports a fine offset of up to one second in either direction. A stored grid correction shifts the track as a whole. Clear preferences with `settings=null`. Per-call window fields take precedence over saved fields. A specific window landing or exit overrides the global pin for that request.

| Setting | Effect |
|---|---|
| `kind` | `kpop`, `edm` or `unknown`. Check genre inference, especially for remixes. |
| `role` | `recognition`, `build`, `payoff`, `bridge`, `reset` or `wildcard` |
| `use_pad` | Use a named pad such as A as entry. Explicit entry takes priority. Unselected pad A is evidence, with disagreement flagged. |
| `favorite` | Extend the default target from 75 to 110 seconds. |
| `min_sec`, `target_sec`, `max_sec` | Soft play targets, normally 60, 75 and 90 seconds. Deviations are flagged. |
| `short_warning_sec`, `min_prep_sec` | Flag short plays and rushed deck loads, normally below 55 and 15 seconds. |
| `protect_bars`, `build_bars` | Default protection is 16 bars and a whole labeled chorus at the landing. Build candidates include 8, 16 and 32 bars. A specific protected end overrides automatic protection. |
| `allow_fakeout` | Allow leaving on the strongest detected drop for a deliberate swap. A pinned exit there otherwise receives a warning. |

If the analysis cannot establish a complete K-pop chorus, check the warning and supply the exact boundaries after listening. Impossible protection and pin combinations stop planning.

## 3. Build an order

Start with `plan_set(playlist_id="123", profile="kpop_festival")` to preserve the order. Pass per-track settings as `pins.windows` keyed by track ID. For an optimized draft use `optimize_set` with the following example.

```json
{
  "playlist_id": "123",
  "profile": "kpop_festival",
  "constraints": {
    "minutes": 120,
    "artist_cooldown": 4,
    "edm_spacing": [2, 4],
    "locked_sequences": [["42", "43"]],
    "role_curve": [{"role": "payoff", "region": [0.65, 0.92]}],
    "windows": {
      "42": {"kind": "kpop", "role": "recognition", "favorite": true},
      "43": {"kind": "edm", "role": "payoff", "entry": 21, "landing": 29}
    }
  }
}
```

Spacing prefers two to four K-pop tracks between EDM tracks. Cooldown counts intervening tracks for the same credited artist. Role regions are fractions of running order. These preferences can yield to mix quality or lack of eligible tracks. Locked sequences must survive in order and stay together when building blocks. The search is heuristic. Infeasible or unsatisfied locked sequences raise an error.

Minutes initially estimate the number of tracks. Specify `size` to choose a different count. The festival solver searches a shortlist of complete windows, using measured play time minus overlaps to approach the target. Check `duration_sec`, `runtime_error_sec`, warnings and order violations. With `keep_order=true` all non-excluded playlist rows stay in place. Use this mode for repeated tracks. Settings key by track ID and affect all occurrences.

## 4. Compare and rehearse

* `validate_transition(a_id="42", b_id="43", a_entry=20.5, a_land=29, a_exit=61, b_entry=21, b_land=29, family="cut", protected_end=45)` checks supplied grid points without moving them. The optional `offsets` keys match the point arguments. Energy and vocal flags use bar summaries.
* `suggest_creative_transitions` accepts two IDs, optional `words_a` and `words_b` for wordplay, and a `callback` motif. It offers scored ideas to audition. It uses title or supplied words and measured sections without downloading songs.
* `compare_sets(before_id=1, before_snapshot=true, after_id=2)` compares an audit to a saved draft. Omit the flag for two plans. Review changed cues, lost payoffs and the shuffled A/B queue. Adjacent track changes affect the incoming and outgoing comparisons.
* `build_show_blocks(plan_id=2)` uses eight proportional sections from opening through finale for shows with enough tracks. Supply `budgets=[{"name":"Warm-up","minutes":20},{"name":"Main","minutes":100}]` for custom sections. Blocks are read-only suggestions with roles, target error and alternate exit points. Revalidate joins when moving them.
* Use `audition_queue` and `stage_audition` with dry run enabled. Rate an auditioned transition via `rate_transition(plan_id=2, pos=1, transition_key="key-from-queue", works=true)` or the run sheet. See [audition details](phase-2-audition.md) for explicit Rekordbox tags. Color alone never records feedback. Old color-only ratings cannot suppress a new audition and are excluded from new training runs.

## 5. Write only after review

`diff_plan` reports protected cues and proposed operations. Ownership follows the playlist and the plan version. Matching cues can be shared across shows. A replan preserves cues claimed by another playlist, edited cues and newly adopted cues. Old ledger rows migrate with their recorded owner. Plans without a playlist have independent ownership. Rekordbox cues remain global per track, so markers for other shows can still be visible on deck.

Use `apply_plan` in dry-run mode first. The real write requires Rekordbox to be closed and takes a backup when there are changes. Applying a festival plan checks for changed analysis. It writes cues only. Playlist reordering is a separate action.
